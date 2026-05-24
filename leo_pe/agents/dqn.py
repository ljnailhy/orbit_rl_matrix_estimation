from collections import deque
from dataclasses import asdict
from pathlib import Path
from typing import Optional, Tuple, Union
import random

import numpy as np
import torch
from torch import nn


class QNetwork(nn.Module):
    def __init__(self, obs_dim: int, action_count: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_count),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class ReplayBuffer:
    def __init__(self, capacity: int = 50000):
        self.data = deque(maxlen=capacity)

    def add(self, obs, action_idx, reward, next_obs, done):
        self.data.append((obs, action_idx, reward, next_obs, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.data, batch_size)
        obs, action_idx, reward, next_obs, done = zip(*batch)
        return (
            np.asarray(obs, dtype=np.float32),
            np.asarray(action_idx, dtype=np.int64),
            np.asarray(reward, dtype=np.float32),
            np.asarray(next_obs, dtype=np.float32),
            np.asarray(done, dtype=np.float32),
        )

    def __len__(self):
        return len(self.data)


class DQNAgent:
    def __init__(
        self,
        obs_dim: int,
        candidate_actions: np.ndarray,
        hidden_dim: int = 128,
        gamma: float = 0.98,
        lr: float = 1e-3,
        batch_size: int = 128,
        target_update_interval: int = 200,
        device: Optional[str] = None,
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.candidate_actions = np.asarray(candidate_actions, dtype=np.float32)
        self.obs_dim = int(obs_dim)
        self.action_count = int(self.candidate_actions.shape[0])
        self.gamma = float(gamma)
        self.batch_size = int(batch_size)
        self.target_update_interval = int(target_update_interval)
        self.q = QNetwork(obs_dim, self.action_count, hidden_dim).to(self.device)
        self.target_q = QNetwork(obs_dim, self.action_count, hidden_dim).to(self.device)
        self.target_q.load_state_dict(self.q.state_dict())
        self.optimizer = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.replay = ReplayBuffer()
        self.update_steps = 0

    @torch.no_grad()
    def act_index(self, obs: np.ndarray, epsilon: float = 0.0) -> int:
        if np.random.random() < epsilon:
            return int(np.random.randint(self.action_count))
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        return int(torch.argmax(self.q(obs_t), dim=1).item())

    def act(self, obs: np.ndarray, epsilon: float = 0.0) -> Tuple[np.ndarray, int]:
        action_idx = self.act_index(obs, epsilon)
        return self.candidate_actions[action_idx].copy(), action_idx

    def update(self) -> dict:
        if len(self.replay) < self.batch_size:
            return {}
        obs, action_idx, reward, next_obs, done = self.replay.sample(self.batch_size)
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        action_t = torch.as_tensor(action_idx, dtype=torch.long, device=self.device).unsqueeze(1)
        reward_t = torch.as_tensor(reward, dtype=torch.float32, device=self.device)
        next_obs_t = torch.as_tensor(next_obs, dtype=torch.float32, device=self.device)
        done_t = torch.as_tensor(done, dtype=torch.float32, device=self.device)

        q_value = self.q(obs_t).gather(1, action_t).squeeze(1)
        with torch.no_grad():
            next_q = self.target_q(next_obs_t).max(dim=1).values
            target = reward_t + self.gamma * (1.0 - done_t) * next_q
        loss = nn.functional.smooth_l1_loss(q_value, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 1.0)
        self.optimizer.step()

        self.update_steps += 1
        if self.update_steps % self.target_update_interval == 0:
            self.target_q.load_state_dict(self.q.state_dict())
        return {"loss": float(loss.item())}

    def save(self, path: Union[str, Path]):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.q.state_dict(),
                "target_state_dict": self.target_q.state_dict(),
                "candidate_actions": self.candidate_actions,
                "obs_dim": self.obs_dim,
                "action_count": self.action_count,
                "gamma": self.gamma,
                "batch_size": self.batch_size,
                "target_update_interval": self.target_update_interval,
            },
            path,
        )

    @classmethod
    def load(cls, path: Union[str, Path], device: Optional[str] = None) -> "DQNAgent":
        ckpt = torch.load(path, map_location=device or ("cuda" if torch.cuda.is_available() else "cpu"))
        agent = cls(
            ckpt["obs_dim"],
            ckpt["candidate_actions"],
            gamma=ckpt.get("gamma", 0.98),
            batch_size=ckpt.get("batch_size", 128),
            target_update_interval=ckpt.get("target_update_interval", 200),
            device=device,
        )
        agent.q.load_state_dict(ckpt["state_dict"])
        agent.target_q.load_state_dict(ckpt.get("target_state_dict", ckpt["state_dict"]))
        agent.q.eval()
        agent.target_q.eval()
        return agent
