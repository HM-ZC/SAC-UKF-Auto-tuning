# sac/trainer.py
from __future__ import annotations
import copy
from dataclasses import asdict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .configuration_sac import SACConfig
from .modeling_sac import DoubleQCritic, SquashSpec, SquashedGaussianActor
from .replay_buffer import ReplayBuffer


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class SACAgent:
    def __init__(self, cfg: SACConfig):
        self.cfg = cfg
        set_seed(cfg.seed)
        self.device = torch.device(cfg.device)

        squash = SquashSpec(action_low=cfg.action_low, action_high=cfg.action_high)

        self.actor = SquashedGaussianActor(
            state_dim=cfg.state_dim,
            action_dim=cfg.action_dim,
            hidden_dims=cfg.actor_net.hidden_dims,
            activation=cfg.actor_net.activation,
            squash=squash,
        ).to(self.device)

        self.critic = DoubleQCritic(
            state_dim=cfg.state_dim,
            action_dim=cfg.action_dim,
            hidden_dims=cfg.critic_net.hidden_dims,
            activation=cfg.critic_net.activation,
        ).to(self.device)

        self.critic_target = copy.deepcopy(self.critic).to(self.device)
        for p in self.critic_target.parameters():
            p.requires_grad = False

        self.log_alpha = torch.tensor([0.0], dtype=torch.float32, device=self.device, requires_grad=True)

        target_entropy = cfg.target_entropy
        if target_entropy is None:
            target_entropy = -float(cfg.action_dim)
        self.target_entropy = float(target_entropy)

        self.actor_opt = optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)
        self.alpha_opt = optim.Adam([self.log_alpha], lr=cfg.temperature_lr)

        self.replay = ReplayBuffer(cfg.replay_capacity, cfg.state_dim, cfg.action_dim, seed=cfg.seed)

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    @torch.no_grad()
    def act(self, state: np.ndarray, deterministic: bool = False) -> np.ndarray:
        s = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        a = self.actor.act(s, deterministic=deterministic)
        return a.squeeze(0).cpu().numpy()

    def add(self, s, a, r, ns, d):
        self.replay.add(s, a, r, ns, d)

    def _soft_update(self):
        tau = self.cfg.tau
        with torch.no_grad():
            for p, tp in zip(self.critic.parameters(), self.critic_target.parameters(), strict=True):
                tp.data.mul_(1.0 - tau)
                tp.data.add_(tau * p.data)

    def update(self, batch_size: int | None = None) -> dict[str, float]:
        if batch_size is None:
            batch_size = self.cfg.batch_size

        s, a, r, ns, d = self.replay.sample(batch_size)
        s = torch.as_tensor(s, dtype=torch.float32, device=self.device)
        a = torch.as_tensor(a, dtype=torch.float32, device=self.device)
        r = torch.as_tensor(r, dtype=torch.float32, device=self.device)
        ns = torch.as_tensor(ns, dtype=torch.float32, device=self.device)
        d = torch.as_tensor(d, dtype=torch.float32, device=self.device)

        # -------- critic --------
        with torch.no_grad():
            na, nlogp = self.actor.sample(ns)
            q1_t, q2_t = self.critic_target(ns, na)
            q_t = torch.min(q1_t, q2_t) - self.alpha.detach() * nlogp
            y = r + (1.0 - d) * self.cfg.discount * q_t

        q1, q2 = self.critic(s, a)
        critic_loss = ((q1 - y).pow(2).mean() + (q2 - y).pow(2).mean())

        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_opt.step()

        # -------- actor --------
        pi, logp_pi = self.actor.sample(s)
        q1_pi, q2_pi = self.critic(s, pi)
        q_pi = torch.min(q1_pi, q2_pi)
        actor_loss = (self.alpha.detach() * logp_pi - q_pi).mean()

        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_opt.step()

        # -------- temperature --------
        alpha_loss = -(self.alpha * (logp_pi.detach() + self.target_entropy)).mean()

        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_opt.step()

        self._soft_update()

        return {
            "loss_critic": float(critic_loss.item()),
            "loss_actor": float(actor_loss.item()),
            "loss_alpha": float(alpha_loss.item()),
            "alpha": float(self.alpha.item()),
            "entropy": float((-logp_pi).mean().item()),
        }

    def save(self, path: str):
        payload = {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            # 用 tensor 存，避免 numpy 参与 pickle
            "log_alpha": self.log_alpha.detach().cpu(),
            # cfg 如果你不需要也可以删掉；保留也没问题（都是基本类型/tuple）
            "cfg": {
                "state_dim": self.cfg.state_dim,
                "action_dim": self.cfg.action_dim,
                "action_low": self.cfg.action_low,
                "action_high": self.cfg.action_high,
                "discount": self.cfg.discount,
                "tau": self.cfg.tau,
                "actor_lr": self.cfg.actor_lr,
                "critic_lr": self.cfg.critic_lr,
                "temperature_lr": self.cfg.temperature_lr,
                "target_entropy": self.cfg.target_entropy,
                "batch_size": self.cfg.batch_size,
                "replay_capacity": self.cfg.replay_capacity,
                "start_steps": self.cfg.start_steps,
                "update_after": self.cfg.update_after,
                "update_every": self.cfg.update_every,
                "utd_ratio": self.cfg.utd_ratio,
                "device": str(self.cfg.device),
                "seed": int(self.cfg.seed),
                "actor_net": {
                    "hidden_dims": tuple(self.cfg.actor_net.hidden_dims),
                    "activation": str(self.cfg.actor_net.activation),
                },
                "critic_net": {
                    "hidden_dims": tuple(self.cfg.critic_net.hidden_dims),
                    "activation": str(self.cfg.critic_net.activation),
                },
            },
        }
        torch.save(payload, path)

    def load(self, path: str):
        # PyTorch 2.6+ 默认 weights_only=True 会导致旧 checkpoint（含 numpy）加载失败
        payload = torch.load(path, map_location=self.device, weights_only=False)

        self.actor.load_state_dict(payload["actor"])
        self.critic.load_state_dict(payload["critic"])
        self.critic_target.load_state_dict(payload["critic_target"])

        # 兼容你旧的保存格式：log_alpha 是 numpy
        log_alpha = payload.get("log_alpha", None)
        if log_alpha is not None:
            with torch.no_grad():
                self.log_alpha.copy_(torch.as_tensor(log_alpha, device=self.device, dtype=torch.float32))

