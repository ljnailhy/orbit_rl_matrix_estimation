from collections import deque
from dataclasses import asdict
from pathlib import Path
from typing import Optional, Tuple, Union
import random

import numpy as np
import torch
from torch import nn

from leo_pe.utils.config import TD3Config


class TD3ReplayBuffer:
    def __init__(self, capacity: int = 80000):
        self.data = deque(maxlen=int(capacity))

    def add(self, obs, action, reward, next_obs, done):
        self.data.append((obs, action, reward, next_obs, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.data, int(batch_size))
        obs, action, reward, next_obs, done = zip(*batch)
        return (
            np.asarray(obs, dtype=np.float32),
            np.asarray(action, dtype=np.float32),
            np.asarray(reward, dtype=np.float32),
            np.asarray(next_obs, dtype=np.float32),
            np.asarray(done, dtype=np.float32),
        )

    def __len__(self):
        return len(self.data)


class TD3Actor(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int, action_limit: float):
        super().__init__()
        self.action_limit = float(action_limit)
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Tanh(),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.action_limit * self.net(obs)


class TD3Critic(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int):
        super().__init__()
        inp = obs_dim + action_dim
        self.q1 = nn.Sequential(
            nn.Linear(inp, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(inp, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([obs, action], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)

    def q1_value(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        x = torch.cat([obs, action], dim=-1)
        return self.q1(x).squeeze(-1)


class TD3Agent:
    def __init__(self, obs_dim: int, action_dim: int, config: Optional[TD3Config] = None, device: Optional[str] = None):
        self.cfg = config or TD3Config()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.actor = TD3Actor(obs_dim, action_dim, self.cfg.hidden_dim, self.cfg.action_limit).to(self.device)
        self.actor_target = TD3Actor(obs_dim, action_dim, self.cfg.hidden_dim, self.cfg.action_limit).to(self.device)
        self.critic = TD3Critic(obs_dim, action_dim, self.cfg.hidden_dim).to(self.device)
        self.critic_target = TD3Critic(obs_dim, action_dim, self.cfg.hidden_dim).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.cfg.actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.cfg.critic_lr)
        self.replay = TD3ReplayBuffer(self.cfg.replay_capacity)
        self.update_steps = 0

    @torch.no_grad()
    def act(self, obs: np.ndarray, noise_std: float = 0.0) -> np.ndarray:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        action = self.actor(obs_t).squeeze(0).cpu().numpy()
        if noise_std > 0:
            action = action + np.random.normal(0.0, noise_std, size=action.shape)
        return np.clip(action, -self.cfg.action_limit, self.cfg.action_limit).astype(np.float32)

    def update(self) -> dict:
        if len(self.replay) < self.cfg.batch_size:
            return {}
        obs, action, reward, next_obs, done = self.replay.sample(self.cfg.batch_size)
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        action_t = torch.as_tensor(action, dtype=torch.float32, device=self.device)
        reward_t = torch.as_tensor(reward, dtype=torch.float32, device=self.device)
        next_obs_t = torch.as_tensor(next_obs, dtype=torch.float32, device=self.device)
        done_t = torch.as_tensor(done, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            noise = torch.randn_like(action_t) * self.cfg.target_policy_noise
            noise = noise.clamp(-self.cfg.target_noise_clip, self.cfg.target_noise_clip)
            next_action = (self.actor_target(next_obs_t) + noise).clamp(-self.cfg.action_limit, self.cfg.action_limit)
            target_q1, target_q2 = self.critic_target(next_obs_t, next_action)
            target_q = torch.min(target_q1, target_q2)
            backup = reward_t + self.cfg.gamma * (1.0 - done_t) * target_q

        q1, q2 = self.critic(obs_t, action_t)
        critic_loss = nn.functional.mse_loss(q1, backup) + nn.functional.mse_loss(q2, backup)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.critic_optimizer.step()

        stats = {"critic_loss": float(critic_loss.item()), "actor_loss": None}
        self.update_steps += 1
        if self.update_steps % self.cfg.policy_delay == 0:
            actor_action = self.actor(obs_t)
            actor_loss = -self.critic.q1_value(obs_t, actor_action).mean()
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
            self.actor_optimizer.step()
            self._soft_update(self.actor_target, self.actor)
            self._soft_update(self.critic_target, self.critic)
            stats["actor_loss"] = float(actor_loss.item())
        return stats

    def _soft_update(self, target: nn.Module, source: nn.Module) -> None:
        with torch.no_grad():
            for target_param, source_param in zip(target.parameters(), source.parameters()):
                target_param.data.mul_(1.0 - self.cfg.tau)
                target_param.data.add_(self.cfg.tau * source_param.data)

    def save(self, path: Union[str, Path]):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "actor_state_dict": self.actor.state_dict(),
                "critic_state_dict": self.critic.state_dict(),
                "actor_target_state_dict": self.actor_target.state_dict(),
                "critic_target_state_dict": self.critic_target.state_dict(),
                "obs_dim": self.obs_dim,
                "action_dim": self.action_dim,
                "td3_config": asdict(self.cfg),
            },
            path,
        )

    @classmethod
    def load(cls, path: Union[str, Path], device: Optional[str] = None) -> "TD3Agent":
        ckpt = torch.load(path, map_location=device or ("cuda" if torch.cuda.is_available() else "cpu"))
        cfg = TD3Config(**ckpt.get("td3_config", {}))
        agent = cls(ckpt["obs_dim"], ckpt["action_dim"], cfg, device=device)
        agent.actor.load_state_dict(ckpt["actor_state_dict"])
        agent.critic.load_state_dict(ckpt["critic_state_dict"])
        agent.actor_target.load_state_dict(ckpt.get("actor_target_state_dict", ckpt["actor_state_dict"]))
        agent.critic_target.load_state_dict(ckpt.get("critic_target_state_dict", ckpt["critic_state_dict"]))
        agent.actor.eval()
        agent.actor_target.eval()
        agent.critic.eval()
        agent.critic_target.eval()
        return agent
