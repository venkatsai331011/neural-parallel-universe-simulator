"""
Causal Graph Neural Network (Causal-GNN)
=========================================
Models relationships between historical events using GraphSAGE
with causal attention to estimate counterfactual outcomes.

Nodes  = events / entities (countries, technologies, leaders)
Edges  = causal relationships (temporal, geographic, thematic)
Task   = predict counterfactual node states after an intervention
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class CausalGNNConfig:
    node_feature_dim: int = 64
    edge_feature_dim: int = 32
    hidden_dim: int = 256
    output_dim: int = 64
    n_layers: int = 4
    n_heads: int = 4
    dropout: float = 0.1
    aggregation: str = "mean"  # mean | max | sum
    use_edge_features: bool = True


class CausalEdgeAttention(nn.Module):
    """
    Attention over incoming edges, weighted by causal strength and directionality.
    Inspired by GAT but with explicit causal edge features.
    """

    def __init__(self, in_dim: int, edge_dim: int, n_heads: int = 4):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = in_dim // n_heads

        self.q_proj = nn.Linear(in_dim, in_dim)
        self.k_proj = nn.Linear(in_dim, in_dim)
        self.v_proj = nn.Linear(in_dim, in_dim)
        self.edge_proj = nn.Linear(edge_dim, n_heads)
        self.out_proj = nn.Linear(in_dim, in_dim)
        self.scale = self.head_dim ** -0.5

    def forward(
        self,
        h_src: torch.Tensor,   # (E, in_dim) source node features
        h_dst: torch.Tensor,   # (E, in_dim) destination node features
        edge_feat: torch.Tensor,  # (E, edge_dim) edge features
    ) -> torch.Tensor:
        E = h_src.size(0)

        q = self.q_proj(h_dst).view(E, self.n_heads, self.head_dim)
        k = self.k_proj(h_src).view(E, self.n_heads, self.head_dim)
        v = self.v_proj(h_src).view(E, self.n_heads, self.head_dim)

        # Causal attention bias from edge features
        edge_bias = self.edge_proj(edge_feat)  # (E, n_heads)

        scores = (q * k).sum(-1) * self.scale + edge_bias  # (E, n_heads)
        attn = torch.sigmoid(scores).unsqueeze(-1)  # (E, n_heads, 1)

        attended = (attn * v).view(E, -1)
        return self.out_proj(attended)


class GraphSAGECausalLayer(nn.Module):
    """
    GraphSAGE layer with causal edge attention.
    Aggregates neighbor features weighted by causal attention.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        edge_dim: int,
        n_heads: int = 4,
        dropout: float = 0.1,
        aggregation: str = "mean",
    ):
        super().__init__()
        self.aggregation = aggregation
        self.causal_attn = CausalEdgeAttention(in_dim, edge_dim, n_heads)
        self.self_proj = nn.Linear(in_dim, out_dim)
        self.neigh_proj = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.GELU()

    def forward(
        self,
        x: torch.Tensor,       # (N, in_dim) node features
        edge_index: torch.Tensor,  # (2, E) [src, dst]
        edge_attr: torch.Tensor,   # (E, edge_dim)
        num_nodes: int,
    ) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]

        # Compute attended messages per edge
        h_src = x[src]  # (E, in_dim)
        h_dst = x[dst]  # (E, in_dim)
        msg = self.causal_attn(h_src, h_dst, edge_attr)  # (E, in_dim)

        # Aggregate messages to destination nodes
        agg = torch.zeros(num_nodes, x.size(-1), device=x.device)
        if self.aggregation == "mean":
            count = torch.zeros(num_nodes, 1, device=x.device)
            agg.scatter_add_(0, dst.unsqueeze(1).expand_as(msg), msg)
            count.scatter_add_(0, dst.unsqueeze(1), torch.ones(len(dst), 1, device=x.device))
            count = count.clamp(min=1)
            agg = agg / count
        elif self.aggregation == "max":
            for i, d in enumerate(dst):
                agg[d] = torch.max(agg[d], msg[i])
        else:
            agg.scatter_add_(0, dst.unsqueeze(1).expand_as(msg), msg)

        # Combine self + aggregated neighbor features
        out = self.self_proj(x) + self.neigh_proj(agg)
        out = self.norm(out)
        out = self.dropout(self.act(out))
        return out


class CausalGNN(nn.Module):
    """
    Full Causal Graph Neural Network.

    Input:
        node_features: (N, node_feature_dim) — event/entity features
        edge_index:    (2, E)                 — causal edges
        edge_attr:     (E, edge_feature_dim)  — edge weights / types
        intervention_mask: (N,) bool          — nodes directly affected

    Output:
        counterfactual_states: (N, output_dim)
        causal_scores:         (N,) — per-node causal influence
    """

    def __init__(self, config: CausalGNNConfig):
        super().__init__()
        self.config = config

        dims = [config.node_feature_dim] + [config.hidden_dim] * (config.n_layers - 1) + [config.output_dim]

        self.layers = nn.ModuleList([
            GraphSAGECausalLayer(
                in_dim=dims[i],
                out_dim=dims[i + 1],
                edge_dim=config.edge_feature_dim,
                n_heads=config.n_heads,
                dropout=config.dropout,
                aggregation=config.aggregation,
            )
            for i in range(config.n_layers)
        ])

        # Intervention encoder — encodes the hypothetical change
        self.intervention_encoder = nn.Sequential(
            nn.Linear(config.node_feature_dim + 1, config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, config.node_feature_dim),
        )

        # Causal influence scorer
        self.influence_head = nn.Sequential(
            nn.Linear(config.output_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

        # Counterfactual state predictor
        self.cf_head = nn.Sequential(
            nn.Linear(config.output_dim * 2, config.output_dim),
            nn.GELU(),
            nn.Linear(config.output_dim, config.output_dim),
        )

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        intervention_mask: Optional[torch.Tensor] = None,
        intervention_magnitude: float = 1.0,
    ) -> dict:
        N = node_features.size(0)
        x = node_features

        # Apply intervention to masked nodes
        if intervention_mask is not None:
            magnitude_vec = torch.full((N, 1), intervention_magnitude, device=x.device)
            intervention_input = torch.cat([x, magnitude_vec], dim=-1)
            intervened = self.intervention_encoder(intervention_input)
            mask_float = intervention_mask.float().unsqueeze(1)
            x = x * (1 - mask_float) + intervened * mask_float

        # Baseline forward pass (without intervention)
        x_base = node_features
        for layer in self.layers:
            x_base = layer(x_base, edge_index, edge_attr, N)

        # Counterfactual forward pass (with intervention)
        x_cf = x
        for layer in self.layers:
            x_cf = layer(x_cf, edge_index, edge_attr, N)

        # Predict counterfactual states
        cf_states = self.cf_head(torch.cat([x_base, x_cf], dim=-1))

        # Causal influence scores
        influence = self.influence_head(x_cf).squeeze(-1)

        return {
            "baseline_states": x_base,
            "counterfactual_states": cf_states,
            "causal_influence": influence,
            "delta": cf_states - x_base,
        }


class KnowledgeGraph:
    """
    Simple in-memory knowledge graph for historical events and entities.
    """

    def __init__(self):
        self.nodes: dict = {}  # id -> {type, features, year}
        self.edges: list = []  # (src, dst, type, weight)
        self._node_counter = 0

    def add_node(self, name: str, node_type: str, year: int, features: Optional[list] = None) -> int:
        node_id = self._node_counter
        self.nodes[node_id] = {
            "id": node_id,
            "name": name,
            "type": node_type,
            "year": year,
            "features": features or [0.0] * 64,
        }
        self._node_counter += 1
        return node_id

    def add_edge(self, src: int, dst: int, edge_type: str, weight: float = 1.0):
        self.edges.append({"src": src, "dst": dst, "type": edge_type, "weight": weight})

    def to_tensors(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Convert to PyTorch tensors for GNN input."""
        if not self.nodes:
            raise ValueError("Graph is empty")

        N = len(self.nodes)
        node_feat = torch.tensor(
            [self.nodes[i]["features"] for i in range(N)], dtype=torch.float32
        )

        if not self.edges:
            edge_index = torch.zeros(2, 0, dtype=torch.long)
            edge_attr = torch.zeros(0, 32, dtype=torch.float32)
        else:
            srcs = [e["src"] for e in self.edges]
            dsts = [e["dst"] for e in self.edges]
            edge_index = torch.tensor([srcs, dsts], dtype=torch.long)
            edge_attr = torch.zeros(len(self.edges), 32, dtype=torch.float32)
            for i, e in enumerate(self.edges):
                edge_attr[i, 0] = e["weight"]

        return node_feat, edge_index, edge_attr
