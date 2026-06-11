"""
Reinforcement Learning Simulator
==================================
Uses PPO (Proximal Policy Optimization) with the RSSM World Model
to simulate long-term societal outcomes under counterfactual interventions.

The "agent" explores policy actions (societal interventions) and the
world model predicts their consequences, enabling simulation without
stepping through expensive real-world data lookups.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass
class PPOConfig:
    obs_dim: int = 64           # world model latent state size
    action_dim: int = 8         # intervention action space
    hidden_dim: int = 256
    n_steps: int = 512          # rollout steps per update
    n_epochs: int = 4           # PPO epochs per update
    batch_size: int = 64
    clip_eps: float = 0.2       # PPO clipping epsilon
    gamma: float = 0.99         # discount factor
    gae_lambda: float = 0.95    # GAE lambda
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    lr: float = 3e-4


class ActorCriticPolicy(nn.Module):
    """
    Combined actor-critic network for the societal intervention agent.
    Actor: selects interventions (discrete × continuous)
    Critic: estimates value of current societal state
    """

    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.action_dim = action_dim

        self.shared = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )

        # Actor head: outputs mean + log_std for continuous actions
        self.actor_mean = nn.Linear(hidden_dim, action_dim)
        self.actor_log_std = nn.Parameter(torch.zeros(action_dim))

        # Critic head: scalar value estimate
        self.critic = nn.Linear(hidden_dim, 1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)
        # Smaller init for actor output
        nn.init.orthogonal_(self.actor_mean.weight, gain=0.01)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            action_mean: (B, action_dim)
            action_log_std: (action_dim,)
            value: (B, 1)
        """
        h = self.shared(obs)
        return self.actor_mean(h), self.actor_log_std, self.critic(h)

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std, value = self.forward(obs)
        std = log_std.exp()
        dist = torch.distributions.Normal(mean, std)

        if action is None:
            action = dist.sample()

        log_prob = dist.log_prob(action).sum(-1, keepdim=True)
        entropy = dist.entropy().sum(-1, keepdim=True)

        return action, log_prob, entropy, value


class RolloutBuffer:
    """Stores rollout trajectories for PPO updates."""

    def __init__(self, n_steps: int, obs_dim: int, action_dim: int, device: torch.device):
        self.n_steps = n_steps
        self.device = device

        self.obs = torch.zeros(n_steps, obs_dim, device=device)
        self.actions = torch.zeros(n_steps, action_dim, device=device)
        self.rewards = torch.zeros(n_steps, 1, device=device)
        self.dones = torch.zeros(n_steps, 1, device=device)
        self.log_probs = torch.zeros(n_steps, 1, device=device)
        self.values = torch.zeros(n_steps, 1, device=device)
        self.advantages = torch.zeros(n_steps, 1, device=device)
        self.returns = torch.zeros(n_steps, 1, device=device)

        self.ptr = 0
        self.full = False

    def add(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        reward: torch.Tensor,
        done: torch.Tensor,
        log_prob: torch.Tensor,
        value: torch.Tensor,
    ):
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.dones[self.ptr] = done
        self.log_probs[self.ptr] = log_prob
        self.values[self.ptr] = value
        self.ptr = (self.ptr + 1) % self.n_steps
        if self.ptr == 0:
            self.full = True

    def compute_gae(self, last_value: torch.Tensor, gamma: float, gae_lambda: float):
        """Compute Generalized Advantage Estimation."""
        gae = 0.0
        for t in reversed(range(self.n_steps)):
            if t == self.n_steps - 1:
                next_value = last_value
                next_non_terminal = 1.0 - self.dones[t]
            else:
                next_value = self.values[t + 1]
                next_non_terminal = 1.0 - self.dones[t]

            delta = self.rewards[t] + gamma * next_value * next_non_terminal - self.values[t]
            gae = delta + gamma * gae_lambda * next_non_terminal * gae
            self.advantages[t] = gae

        self.returns = self.advantages + self.values

    def get_batches(self, batch_size: int):
        """Yield random mini-batches."""
        indices = torch.randperm(self.n_steps, device=self.device)
        for start in range(0, self.n_steps, batch_size):
            idx = indices[start : start + batch_size]
            yield (
                self.obs[idx],
                self.actions[idx],
                self.log_probs[idx],
                self.advantages[idx],
                self.returns[idx],
            )


class SocietalRewardFunction:
    """
    Computes reward signal for the RL agent based on societal wellbeing.
    Combines multiple dimension scores into a scalar reward.
    """

    DIMENSION_WEIGHTS = {
        "economy": 0.25,
        "technology": 0.20,
        "education": 0.20,
        "population": 0.15,
        "politics": 0.10,
        "environment": 0.10,
    }

    def __call__(
        self,
        state: torch.Tensor,     # (B, obs_dim) decoded societal state
        prev_state: torch.Tensor,
    ) -> torch.Tensor:
        """
        Reward = weighted progress across dimensions + stability bonus.
        """
        # Assume state is 6-dimensional (one per societal dimension)
        if state.size(-1) >= 6:
            dims = state[:, :6]
            prev_dims = prev_state[:, :6]
            progress = (dims - prev_dims).clamp(-10, 10)  # per-dim progress

            weights = torch.tensor(
                list(self.DIMENSION_WEIGHTS.values()),
                device=state.device,
            )
            weighted_progress = (progress * weights).sum(-1, keepdim=True)

            # Stability bonus: penalize high variance across dimensions
            variance = dims.var(dim=-1, keepdim=True)
            stability_bonus = -0.1 * variance

            reward = weighted_progress + stability_bonus
        else:
            reward = (state - prev_state).mean(-1, keepdim=True)

        return reward


class RLSimulator:
    """
    Full PPO-based RL Simulator.
    Uses the RSSM World Model as the simulation environment.
    """

    def __init__(self, config: PPOConfig):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.policy = ActorCriticPolicy(
            config.obs_dim, config.action_dim, config.hidden_dim
        ).to(self.device)

        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=config.lr, eps=1e-5)
        self.buffer = RolloutBuffer(config.n_steps, config.obs_dim, config.action_dim, self.device)
        self.reward_fn = SocietalRewardFunction()

    def simulate_with_world_model(
        self,
        world_model,
        initial_state: Dict[str, torch.Tensor],
        n_steps: int = 50,
    ) -> Dict[str, torch.Tensor]:
        """
        Run a full RL trajectory using the RSSM world model.

        Args:
            world_model: trained RSSM WorldModel
            initial_state: initial RSSM hidden state
            n_steps: number of simulation steps (years)

        Returns:
            Trajectory dict with predictions and cumulative rewards
        """
        state = initial_state
        obs = torch.cat([state["h1"], state["z"]], dim=-1)[
            :, : self.config.obs_dim
        ]  # Extract obs from state

        all_preds, all_rewards, all_actions = [], [], []
        prev_obs = obs.clone()
        total_reward = torch.zeros(obs.size(0), 1, device=self.device)

        self.policy.eval()
        with torch.no_grad():
            for step in range(n_steps):
                # Policy selects action (intervention)
                action, log_prob, entropy, value = self.policy.get_action_and_value(obs)
                action_clamped = action.tanh()  # Bound actions to [-1, 1]

                # World model imagines next state
                state, out = world_model.imagine_step(action_clamped, state)
                pred = out["prediction"]
                all_preds.append(pred)

                # Compute reward
                obs_new = torch.cat([state["h1"], state["z"]], dim=-1)[
                    :, : self.config.obs_dim
                ]
                reward = self.reward_fn(obs_new, prev_obs)
                total_reward += reward
                all_rewards.append(reward)
                all_actions.append(action_clamped)

                prev_obs = obs_new
                obs = obs_new

        return {
            "predictions": torch.stack(all_preds, dim=1),
            "rewards": torch.stack(all_rewards, dim=1),
            "actions": torch.stack(all_actions, dim=1),
            "total_reward": total_reward,
            "steps": n_steps,
        }

    def ppo_update(self, obs: torch.Tensor) -> Dict[str, float]:
        """Single PPO update step."""
        losses = []
        for _ in range(self.config.n_epochs):
            for batch_obs, batch_actions, old_log_probs, advantages, returns in self.buffer.get_batches(
                self.config.batch_size
            ):
                _, new_log_probs, entropy, values = self.policy.get_action_and_value(
                    batch_obs, batch_actions
                )

                ratio = (new_log_probs - old_log_probs).exp()
                adv_norm = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                # Clipped surrogate objective
                surr1 = ratio * adv_norm
                surr2 = ratio.clamp(1 - self.config.clip_eps, 1 + self.config.clip_eps) * adv_norm
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss
                value_loss = F.mse_loss(values, returns)

                # Entropy bonus
                entropy_loss = -entropy.mean()

                loss = (
                    policy_loss
                    + self.config.value_coef * value_loss
                    + self.config.entropy_coef * entropy_loss
                )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.config.max_grad_norm)
                self.optimizer.step()
                losses.append(loss.item())

        return {"ppo_loss": np.mean(losses) if losses else 0.0}
