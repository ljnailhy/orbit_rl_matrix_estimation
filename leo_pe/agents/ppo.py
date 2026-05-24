from typing import Optional, Tuple, Dict, Union
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from leo_pe.utils.config import PPOConfig


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
        )
        self.actor_mean = nn.Linear(hidden_dim, action_dim)
        self.critic = nn.Linear(hidden_dim, 1)
        self.log_std = nn.Parameter(torch.full((action_dim,), -0.4))

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.shared(obs)
        mean = self.actor_mean(h)
        value = self.critic(h).squeeze(-1)
        log_std = self.log_std.expand_as(mean)
        return mean, log_std, value

    def distribution(self, obs: torch.Tensor) -> Tuple[Normal, torch.Tensor]:
        mean, log_std, value = self.forward(obs)
        std = torch.exp(log_std).clamp(1e-4, 10.0)
        return Normal(mean, std), value


class RolloutBuffer:
    def __init__(self):
        self.obs = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.dones = []
        self.values = []

    def add(self, obs, action, log_prob, reward, done, value):
        self.obs.append(obs)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.dones.append(done)
        self.values.append(value)

    def clear(self):
        self.__init__()

    def __len__(self):
        return len(self.rewards)


class PPOAgent:
    def __init__(self, obs_dim: int, action_dim: int, config: Optional[PPOConfig] = None, device: Optional[str] = None):
        self.cfg = config or PPOConfig()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.net = ActorCritic(obs_dim, action_dim, self.cfg.hidden_dim).to(self.device)
        self.optimizer = torch.optim.Adam([
            {"params": list(self.net.shared.parameters()) + list(self.net.actor_mean.parameters()) + [self.net.log_std], "lr": self.cfg.policy_lr},
            {"params": self.net.critic.parameters(), "lr": self.cfg.value_lr},
        ])
        self.buffer = RolloutBuffer()
        self.obs_dim = obs_dim
        self.action_dim = action_dim

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = False) -> Tuple[np.ndarray, float, float]:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        dist, value = self.net.distribution(obs_t)
        if deterministic:
            action_t = dist.mean
        else:
            action_t = dist.sample()
        log_prob_t = dist.log_prob(action_t).sum(dim=-1)
        return (
            action_t.squeeze(0).cpu().numpy().astype(np.float32),
            float(log_prob_t.item()),
            float(value.item()),
        )

    def store(self, obs, action, log_prob, reward, done, value):
        self.buffer.add(obs, action, log_prob, reward, done, value)

    @torch.no_grad()
    def _bootstrap_value(self, obs: np.ndarray) -> float:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        _, value = self.net.distribution(obs_t)
        return float(value.item())

    def compute_gae(self, last_value: float) -> Tuple[np.ndarray, np.ndarray]:
        rewards = np.asarray(self.buffer.rewards, dtype=np.float32)
        dones = np.asarray(self.buffer.dones, dtype=np.float32)
        values = np.asarray(self.buffer.values + [last_value], dtype=np.float32)
        advantages = np.zeros_like(rewards, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(len(rewards))):
            nonterminal = 1.0 - dones[t]
            delta = rewards[t] + self.cfg.gamma * values[t + 1] * nonterminal - values[t]
            gae = delta + self.cfg.gamma * self.cfg.gae_lambda * nonterminal * gae
            advantages[t] = gae
        returns = advantages + values[:-1]
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        return advantages.astype(np.float32), returns.astype(np.float32)

    def update(self, last_obs: np.ndarray) -> Dict:
        if len(self.buffer) == 0:
            return {}
        last_value = self._bootstrap_value(last_obs)
        advantages, returns = self.compute_gae(last_value)

        obs = torch.as_tensor(np.asarray(self.buffer.obs), dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(np.asarray(self.buffer.actions), dtype=torch.float32, device=self.device)
        old_log_probs = torch.as_tensor(np.asarray(self.buffer.log_probs), dtype=torch.float32, device=self.device)
        advantages_t = torch.as_tensor(advantages, dtype=torch.float32, device=self.device)
        returns_t = torch.as_tensor(returns, dtype=torch.float32, device=self.device)

        n = obs.shape[0]
        idx = np.arange(n)
        stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0}
        updates = 0

        for _ in range(self.cfg.train_epochs):
            np.random.shuffle(idx)
            for start in range(0, n, self.cfg.minibatch_size):
                mb = idx[start:start + self.cfg.minibatch_size]
                dist, value = self.net.distribution(obs[mb])
                log_probs = dist.log_prob(actions[mb]).sum(dim=-1)
                entropy = dist.entropy().sum(dim=-1).mean()

                ratio = torch.exp(log_probs - old_log_probs[mb])
                unclipped = ratio * advantages_t[mb]
                clipped = torch.clamp(ratio, 1.0 - self.cfg.clip_ratio, 1.0 + self.cfg.clip_ratio) * advantages_t[mb]
                policy_loss = -torch.min(unclipped, clipped).mean()
                value_loss = nn.functional.mse_loss(value, returns_t[mb])
                loss = policy_loss + self.cfg.value_coef * value_loss - self.cfg.entropy_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = (old_log_probs[mb] - log_probs).mean().abs().item()
                stats["policy_loss"] += float(policy_loss.item())
                stats["value_loss"] += float(value_loss.item())
                stats["entropy"] += float(entropy.item())
                stats["approx_kl"] += float(approx_kl)
                updates += 1

        for k in stats:
            stats[k] /= max(updates, 1)
        self.buffer.clear()
        return stats

    def save(self, path: Union[str, Path]):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "state_dict": self.net.state_dict(),
            "obs_dim": self.obs_dim,
            "action_dim": self.action_dim,
            "ppo_config": asdict(self.cfg),
        }, path)

    @classmethod
    def load(cls, path: Union[str, Path], device: Optional[str] = None) -> "PPOAgent":
        ckpt = torch.load(path, map_location=device or ("cuda" if torch.cuda.is_available() else "cpu"))
        cfg = PPOConfig(**ckpt.get("ppo_config", {}))
        agent = cls(ckpt["obs_dim"], ckpt["action_dim"], cfg, device=device)
        agent.net.load_state_dict(ckpt["state_dict"])
        agent.net.eval()
        return agent
