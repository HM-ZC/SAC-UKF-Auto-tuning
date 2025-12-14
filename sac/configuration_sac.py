# sac/configuration_sac.py
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Tuple, Optional


@dataclass(frozen=True)
class NetworkConfig:
    hidden_dims: Tuple[int, ...] = (256, 256)
    activation: str = "relu"  # "relu" | "silu"


@dataclass
class SACConfig:
    # env dims
    state_dim: int = 18
    action_dim: int = 19
    action_low: float = -2.0
    action_high: float = 2.0

    # SAC hyperparams
    discount: float = 0.99
    tau: float = 0.005

    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    temperature_lr: float = 1e-4

    # entropy
    target_entropy: Optional[float] = None  # if None => -action_dim

    # training
    batch_size: int = 256
    replay_capacity: int = 200_000
    start_steps: int = 2000          # random actions before using actor
    update_after: int = 2000         # start updates after this many env steps
    update_every: int = 1            # update frequency
    utd_ratio: int = 1               # updates per env step

    # misc
    device: str = "cpu"
    seed: int = 0

    # nets (关键修复：用 default_factory)
    actor_net: NetworkConfig = field(default_factory=lambda: NetworkConfig(hidden_dims=(256, 256), activation="relu"))
    critic_net: NetworkConfig = field(default_factory=lambda: NetworkConfig(hidden_dims=(256, 256), activation="relu"))
