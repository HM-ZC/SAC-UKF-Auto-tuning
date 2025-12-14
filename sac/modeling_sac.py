# sac/modeling_sac.py
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _make_activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "relu":
        return nn.ReLU()
    if name == "silu":
        return nn.SiLU()
    raise ValueError(f"Unknown activation: {name}")


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dims: Tuple[int, ...], activation: str, out_dim: int):
        super().__init__()
        act = _make_activation(activation)
        layers = []
        last = in_dim
        for h in hidden_dims:
            layers += [nn.Linear(last, h), act]
            last = h
        layers += [nn.Linear(last, out_dim)]
        self.net = nn.Sequential(*layers)

        # mild init
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class SquashSpec:
    action_low: float = -2.0
    action_high: float = 2.0
    log_std_min: float = -5.0
    log_std_max: float = 2.0


class SquashedGaussianActor(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dims: Tuple[int, ...], activation: str, squash: SquashSpec):
        super().__init__()
        self.action_dim = action_dim
        self.squash = squash
        self.base = MLP(state_dim, hidden_dims, activation, out_dim=action_dim * 2)

    def forward(self, s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.base(s)
        mu, log_std = out.chunk(2, dim=-1)
        log_std = torch.clamp(log_std, self.squash.log_std_min, self.squash.log_std_max)
        return mu, log_std

    def sample(self, s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            a: squashed action in [low, high]
            logp: log pi(a|s) with tanh correction
        """
        mu, log_std = self(s)
        std = torch.exp(log_std)
        eps = torch.randn_like(mu)
        u = mu + eps * std  # reparam

        # tanh squash
        a_tanh = torch.tanh(u)

        # scale to [low, high]
        low, high = self.squash.action_low, self.squash.action_high
        a = (a_tanh + 1.0) * 0.5 * (high - low) + low

        # log prob of Gaussian
        # log N(u; mu, std) = -0.5*((u-mu)/std)^2 - log(std) - 0.5*log(2pi)
        logp_u = (-0.5 * (((u - mu) / (std + 1e-8)) ** 2) - log_std - 0.5 * math.log(2 * math.pi)).sum(dim=-1, keepdim=True)

        # tanh correction: sum log(1 - tanh(u)^2)
        # but we scaled afterwards, scaling is affine => constant Jacobian absorbed; we ignore it since it shifts by constant.
        logp = logp_u - torch.log(1.0 - a_tanh.pow(2) + 1e-6).sum(dim=-1, keepdim=True)
        return a, logp

    @torch.no_grad()
    def act(self, s: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        mu, log_std = self(s)
        if deterministic:
            u = mu
        else:
            u = mu + torch.randn_like(mu) * torch.exp(log_std)
        a_tanh = torch.tanh(u)
        low, high = self.squash.action_low, self.squash.action_high
        a = (a_tanh + 1.0) * 0.5 * (high - low) + low
        return a


class QCritic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dims: Tuple[int, ...], activation: str):
        super().__init__()
        self.q = MLP(state_dim + action_dim, hidden_dims, activation, out_dim=1)

    def forward(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        x = torch.cat([s, a], dim=-1)
        return self.q(x)


class DoubleQCritic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dims: Tuple[int, ...], activation: str):
        super().__init__()
        self.q1 = QCritic(state_dim, action_dim, hidden_dims, activation)
        self.q2 = QCritic(state_dim, action_dim, hidden_dims, activation)

    def forward(self, s: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.q1(s, a), self.q2(s, a)
