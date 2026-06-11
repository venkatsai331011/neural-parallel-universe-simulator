"""
Temporal Transformer
====================
Learns historical evolution patterns from time-series data.
Architecture: 12-layer Transformer encoder with positional encoding,
multi-head self-attention, and a regression head for forecasting.
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class TemporalTransformerConfig:
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 12
    d_ff: int = 1024
    dropout: float = 0.1
    max_seq_len: int = 512
    n_dimensions: int = 6       # 6 societal dimensions
    n_intervention_types: int = 8
    output_horizon: int = 50    # years to forecast
    use_causal_mask: bool = False


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, d_model)
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class TemporalAttention(nn.Module):
    """Multi-head attention with optional temporal masking."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_k = d_model // n_heads
        self.n_heads = n_heads
        self.q = nn.Linear(d_model, d_model, bias=False)
        self.k = nn.Linear(d_model, d_model, bias=False)
        self.v = nn.Linear(d_model, d_model, bias=False)
        self.out = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.scale = math.sqrt(self.d_k)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        k = self.k(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        v = self.v(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.attn_drop(attn_weights)

        out = torch.matmul(attn_weights, v)
        out = out.transpose(1, 2).contiguous().view(B, T, -1)
        return self.out(out), attn_weights


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.attn = TemporalAttention(d_model, n_heads, dropout)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        attn_out, attn_weights = self.attn(self.norm1(x), mask)
        x = x + self.drop1(attn_out)
        x = x + self.drop2(self.ff(self.norm2(x)))
        return x, attn_weights


class TemporalTransformer(nn.Module):
    """
    Full Temporal Transformer for historical pattern learning.

    Input:
        time_series: (B, T, n_dimensions)  — historical indicator values
        years:       (B, T)                 — integer year values
        intervention_type: (B,)             — intervention category id

    Output:
        forecast:    (B, output_horizon, n_dimensions)
        attn_maps:   list of (B, n_heads, T, T) per layer
    """

    def __init__(self, config: TemporalTransformerConfig):
        super().__init__()
        self.config = config

        # Input projection
        self.input_proj = nn.Linear(config.n_dimensions, config.d_model)

        # Year embedding (continuous → embedding via sinusoidal)
        self.year_proj = nn.Linear(1, config.d_model // 4)

        # Intervention type embedding
        self.intervention_embed = nn.Embedding(
            config.n_intervention_types + 1, config.d_model // 4
        )

        # Combine projections
        self.combine = nn.Linear(
            config.d_model + config.d_model // 4 + config.d_model // 4,
            config.d_model,
        )

        self.pos_enc = SinusoidalPositionalEncoding(
            config.d_model, config.max_seq_len, config.dropout
        )

        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    config.d_model, config.n_heads, config.d_ff, config.dropout
                )
                for _ in range(config.n_layers)
            ]
        )

        self.norm = nn.LayerNorm(config.d_model)

        # Forecast head
        self.forecast_head = nn.Sequential(
            nn.Linear(config.d_model, config.d_model // 2),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_model // 2, config.output_horizon * config.n_dimensions),
        )

        # Confidence head
        self.confidence_head = nn.Sequential(
            nn.Linear(config.d_model, 64),
            nn.GELU(),
            nn.Linear(64, config.output_horizon),
            nn.Sigmoid(),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def forward(
        self,
        time_series: torch.Tensor,
        years: torch.Tensor,
        intervention_type: Optional[torch.Tensor] = None,
        return_attentions: bool = False,
    ) -> dict:
        B, T, _ = time_series.shape

        # Project inputs
        x = self.input_proj(time_series)  # (B, T, d_model)

        # Year features
        year_norm = years.float().unsqueeze(-1) / 2100.0  # normalize
        year_feat = self.year_proj(year_norm)  # (B, T, d_model//4)

        # Intervention type
        if intervention_type is not None:
            int_emb = self.intervention_embed(intervention_type)  # (B, d_model//4)
            int_emb = int_emb.unsqueeze(1).expand(-1, T, -1)
        else:
            int_emb = torch.zeros(B, T, self.config.d_model // 4, device=x.device)

        # Combine
        x = self.combine(torch.cat([x, year_feat, int_emb], dim=-1))
        x = self.pos_enc(x)

        all_attn = []
        for layer in self.layers:
            x, attn = layer(x)
            if return_attentions:
                all_attn.append(attn)

        x = self.norm(x)
        cls_token = x[:, -1]  # Use last position as summary token

        forecast_flat = self.forecast_head(cls_token)
        forecast = forecast_flat.view(B, self.config.output_horizon, self.config.n_dimensions)
        confidence = self.confidence_head(cls_token)

        return {
            "forecast": forecast,
            "confidence": confidence,
            "hidden": x,
            "attentions": all_attn if return_attentions else [],
        }

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_temporal_transformer(pretrained_path: Optional[str] = None) -> TemporalTransformer:
    config = TemporalTransformerConfig()
    model = TemporalTransformer(config)
    if pretrained_path:
        state = torch.load(pretrained_path, map_location="cpu")
        model.load_state_dict(state, strict=False)
    return model
