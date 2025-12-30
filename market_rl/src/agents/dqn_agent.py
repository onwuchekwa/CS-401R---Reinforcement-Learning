import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from ..networks.q_network import QNetwork


class DQNAgent:
    def __init__(self, obs_shape, n_actions, cfg, device="cpu", dueling=False):
        self.device = torch.device(device)
        self.obs_shape = tuple(obs_shape)
        self.n_actions = int(n_actions)
        agent_cfg = cfg["agent"]
        self.gamma = float(agent_cfg.get("gamma", 0.99))
        self.lr = float(agent_cfg.get("lr", 1e-4))
        self.batch_size = int(agent_cfg.get("batch_size", 256))
        self.double_dqn = bool(agent_cfg.get("double_dqn", True))
        hidden = tuple(agent_cfg.get("hidden_sizes", [256, 256]))

        self.policy_net = QNetwork(self.obs_shape, self.n_actions, hidden, dueling).to(
            self.device
        )
        self.target_net = QNetwork(self.obs_shape, self.n_actions, hidden, dueling).to(
            self.device
        )
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.lr)
        self.loss_fn = nn.SmoothL1Loss()

        train_cfg = cfg["train"]
        self.eps_start = float(train_cfg.get("epsilon_start", 1.0))
        self.eps_end = float(train_cfg.get("epsilon_end", 0.05))
        self.eps_decay = float(train_cfg.get("epsilon_decay_steps", 50000))
        self.step_count = 0

    def act(self, obs, epsilon=None):
        if epsilon is None:
            frac = min(1.0, self.step_count / max(1, self.eps_decay))
            epsilon = self.eps_start + frac * (self.eps_end - self.eps_start)
        self.step_count += 1
        if random.random() < epsilon:
            return random.randrange(self.n_actions)
        self.policy_net.eval()
        with torch.no_grad():
            x = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            q = self.policy_net(x)
            action = int(torch.argmax(q, dim=1).item())
        return action

    def train_step(self, batch):
        obs_b, act_b, rew_b, next_obs_b, done_b = batch
        obs = torch.tensor(obs_b, dtype=torch.float32, device=self.device)
        acts = torch.tensor(act_b, dtype=torch.long, device=self.device).unsqueeze(1)
        rews = torch.tensor(rew_b, dtype=torch.float32, device=self.device).unsqueeze(1)
        next_obs = torch.tensor(next_obs_b, dtype=torch.float32, device=self.device)
        dones = torch.tensor(
            done_b.astype(np.float32), dtype=torch.float32, device=self.device
        ).unsqueeze(1)

        q_vals = self.policy_net(obs).gather(1, acts)

        with torch.no_grad():
            if self.double_dqn:
                next_actions = self.policy_net(next_obs).argmax(dim=1, keepdim=True)
                next_q = self.target_net(next_obs).gather(1, next_actions)
            else:
                next_q, _ = self.target_net(next_obs).max(dim=1, keepdim=True)
            target = rews + (1.0 - dones) * (self.gamma * next_q)

        loss = self.loss_fn(q_vals, target)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10.0)
        self.optimizer.step()
        return float(loss.item())

    def update_target(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def save(self, path):
        torch.save(self.policy_net.state_dict(), path)

    def load(self, path):
        state = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(state)
        self.update_target()
