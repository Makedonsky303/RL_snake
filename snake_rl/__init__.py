"""Snake environment for reinforcement learning experiments."""

import gymnasium as gym

from .core import (
    CAUSE_NAMES,
    FEATURE_NAMES,
    N_ACTIONS,
    STRAIGHT,
    TURN_LEFT,
    TURN_RIGHT,
    RewardConfig,
    SnakeCore,
    features_to_index,
)
from .env import SnakeEnv, VecSnakeEnv

gym.register(id="Snake-v0", entry_point="snake_rl.env:SnakeEnv")

__all__ = [
    "CAUSE_NAMES",
    "FEATURE_NAMES",
    "N_ACTIONS",
    "STRAIGHT",
    "TURN_LEFT",
    "TURN_RIGHT",
    "RewardConfig",
    "SnakeCore",
    "SnakeEnv",
    "VecSnakeEnv",
    "features_to_index",
]
