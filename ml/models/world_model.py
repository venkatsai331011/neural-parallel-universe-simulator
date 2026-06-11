"""
World Model — Recurrent State Space Model (RSSM)
================================================
Dreamer-inspired world model for predicting societal state transitions
under counterfactual interventions.

Components:
  - Representation model:  p(z_t | h_t, x_t)
  - Transition model:      p(z_t | h_t) (prior, no observation)
  - Recurrent model:       h_t = f(h_{t-1}, z_{t-1}, a_{t-1})
  - Decoder:               p(x_t | h_t, z_t)

Used to "imagine" alternative futures by running the transition
model forward without real observations.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional, Tuple, Dict


@dataclass
class RSSMConfig:
    obs_dim: int = 64          # observation (societal state) dimension
    action_dim: int = 16       # action (intervention) dimension
    det_dim: int = 256         # deterministic RNN hidden state size
    stoch_dim: int = 32        # stochastic latent variable size
    stoch_classes: int = 32    # categorical dimensions (discrete latents)
    embed_dim: int = 128       # encoder output size
    hidden_dim: int = 256
    dropout: float = 0.1
    unroll_steps: int = 50     # imagination horizon (years)


class MultiLayerGRU(nn.Module):
    """2-layer GRU for the recurrent backbone."""

    def __init__(self, input_dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.gru1 = nn.GRUCell(input_dim, hidden_dim)
        self.gru2 = nn.GRUCell(hidden_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, h: Tuple[torch.Tensor, torch.Tensor]
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        h1, h2 = h
        h1_new = self.norm1(self.gru1(x, h1))
        h2_new = self.norm2(self.gru2(self.dropout(h1_new), h2))
        return h2_new, (h1_new, h2_new)


class StochasticLatentEncoder(nn.Module):
    """Encodes (h_t, x_t) → posterior distribution over z_t."""

    def __init__(self, det_dim: int, obs_dim: int, stoch_dim: int, stoch_classes: int, hidden_dim: int):
        super().__init__()
        self.stoch_dim = stoch_dim
        self.stoch_classes = stoch_classes
        self.net = nn.Sequential(
            nn.Linear(det_dim + obs_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, stoch_dim * stoch_classes),
        )

    def forward(self, h: torch.Tensor, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.net(torch.cat([h, x], dim=-1))
        logits = logits.view(-1, self.stoch_dim, self.stoch_classes)
        # Straight-through gumbel softmax for discrete latents
        z = F.gumbel_softmax(logits, tau=1.0, hard=True, dim=-1)
        z_flat = z.view(-1, self.stoch_dim * self.stoch_classes)
        return z_flat, logits


class StochasticLatentPrior(nn.Module):
    """Predicts prior distribution over z_t from h_t (imagination prior)."""

    def __init__(self, det_dim: int, stoch_dim: int, stoch_classes: int, hidden_dim: int):
        super().__init__()
        self.stoch_dim = stoch_dim
        self.stoch_classes = stoch_classes
        self.net = nn.Sequential(
            nn.Linear(det_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, stoch_dim * stoch_classes),
        )

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.net(h)
        logits = logits.view(-1, self.stoch_dim, self.stoch_classes)
        z = F.gumbel_softmax(logits, tau=1.0, hard=True, dim=-1)
        z_flat = z.view(-1, self.stoch_dim * self.stoch_classes)
        return z_flat, logits


class ObservationEncoder(nn.Module):
    """Encodes societal state observation → embedding."""

    def __init__(self, obs_dim: int, embed_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, embed_dim),
            nn.ELU(),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ObservationDecoder(nn.Module):
    """Decodes (h_t, z_t) → reconstructed societal state."""

    def __init__(self, det_dim: int, stoch_flat_dim: int, obs_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(det_dim + stoch_flat_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ELU(),
            nn.Linear(hidden_dim // 2, obs_dim),
        )

    def forward(self, h: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([h, z], dim=-1))


class WorldModel(nn.Module):
    """
    RSSM World Model.

    Supports:
      1. Encoding real observations into latent states
      2. Imagining futures under interventions (no real observations)
      3. Decoding latent states back to societal indicators
    """

    def __init__(self, config: RSSMConfig):
        super().__init__()
        self.config = config
        stoch_flat = config.stoch_dim * config.stoch_classes

        self.encoder = ObservationEncoder(config.obs_dim, config.embed_dim)
        self.rnn = MultiLayerGRU(
            input_dim=stoch_flat + config.action_dim,
            hidden_dim=config.det_dim,
            dropout=config.dropout,
        )
        self.posterior = StochasticLatentEncoder(
            config.det_dim, config.embed_dim, config.stoch_dim, config.stoch_classes, config.hidden_dim
        )
        self.prior = StochasticLatentPrior(
            config.det_dim, config.stoch_dim, config.stoch_classes, config.hidden_dim
        )
        self.decoder = ObservationDecoder(
            config.det_dim, stoch_flat, config.obs_dim, config.hidden_dim
        )

        # Reward head (predicts societal "wellbeing" score)
        self.reward_head = nn.Sequential(
            nn.Linear(config.det_dim + stoch_flat, 128),
            nn.ELU(),
            nn.Linear(128, 1),
        )

    def initial_state(self, batch_size: int, device: torch.device) -> Dict[str, torch.Tensor]:
        stoch_flat = self.config.stoch_dim * self.config.stoch_classes
        return {
            "h1": torch.zeros(batch_size, self.config.det_dim, device=device),
            "h2": torch.zeros(batch_size, self.config.det_dim, device=device),
            "z": torch.zeros(batch_size, stoch_flat, device=device),
        }

    def observe_step(
        self,
        obs: torch.Tensor,      # (B, obs_dim) current observation
        action: torch.Tensor,   # (B, action_dim) intervention
        state: Dict[str, torch.Tensor],
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """One step with real observation (training)."""
        h1, h2, z_prev = state["h1"], state["h2"], state["z"]
        h_new, (h1_new, h2_new) = self.rnn(
            torch.cat([z_prev, action], dim=-1), (h1, h2)
        )
        embed = self.encoder(obs)
        z_post, post_logits = self.posterior(h_new, embed)
        z_prior, prior_logits = self.prior(h_new)

        new_state = {"h1": h1_new, "h2": h2_new, "z": z_post, "h": h_new}
        outputs = {
            "z_post": z_post,
            "z_prior": z_prior,
            "post_logits": post_logits,
            "prior_logits": prior_logits,
            "h": h_new,
            "reconstruction": self.decoder(h_new, z_post),
            "reward": self.reward_head(torch.cat([h_new, z_post], dim=-1)),
        }
        return new_state, outputs

    def imagine_step(
        self,
        action: torch.Tensor,
        state: Dict[str, torch.Tensor],
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """One imagination step — no real observation (inference)."""
        h1, h2, z_prev = state["h1"], state["h2"], state["z"]
        h_new, (h1_new, h2_new) = self.rnn(
            torch.cat([z_prev, action], dim=-1), (h1, h2)
        )
        z_prior, prior_logits = self.prior(h_new)
        new_state = {"h1": h1_new, "h2": h2_new, "z": z_prior, "h": h_new}
        outputs = {
            "z": z_prior,
            "h": h_new,
            "prediction": self.decoder(h_new, z_prior),
            "reward": self.reward_head(torch.cat([h_new, z_prior], dim=-1)),
        }
        return new_state, outputs

    def imagine_trajectory(
        self,
        initial_state: Dict[str, torch.Tensor],
        action_sequence: torch.Tensor,  # (B, T, action_dim)
    ) -> Dict[str, torch.Tensor]:
        """
        Roll out an imagined trajectory of T steps.
        Used to simulate alternative futures under a sequence of interventions.
        """
        B, T, _ = action_sequence.shape
        state = initial_state
        predictions, rewards, zs, hs = [], [], [], []

        for t in range(T):
            state, out = self.imagine_step(action_sequence[:, t], state)
            predictions.append(out["prediction"])
            rewards.append(out["reward"])
            zs.append(out["z"])
            hs.append(out["h"])

        return {
            "predictions": torch.stack(predictions, dim=1),  # (B, T, obs_dim)
            "rewards": torch.stack(rewards, dim=1),           # (B, T, 1)
            "latents": torch.stack(zs, dim=1),
            "hiddens": torch.stack(hs, dim=1),
        }

    def rssm_loss(
        self,
        post_logits: torch.Tensor,
        prior_logits: torch.Tensor,
        obs: torch.Tensor,
        recon: torch.Tensor,
        beta: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        """Compute reconstruction + KL divergence loss."""
        recon_loss = F.mse_loss(recon, obs, reduction="mean")
        kl = F.kl_div(
            F.log_softmax(prior_logits, dim=-1),
            F.softmax(post_logits.detach(), dim=-1),
            reduction="batchmean",
        )
        total = recon_loss + beta * kl
        return {"total": total, "reconstruction": recon_loss, "kl": kl}
