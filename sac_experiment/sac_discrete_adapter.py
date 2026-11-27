"""Adapt AgGym's discrete treatments to SAC's continuous action interface."""

import numpy as np
import gymnasium as gym
from gymnasium import spaces


class DiscreteTreatmentActionWrapper(gym.ActionWrapper):
    """Choose one discrete treatment by taking the maximum actor output."""

    def __init__(self, env):
        super().__init__(env)
        if not isinstance(self.env.action_space, spaces.Discrete):
            raise TypeError(
                "DiscreteTreatmentActionWrapper requires a Discrete action space"
            )
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.env.action_space.n,),
            dtype=np.float32,
        )

    def action(self, action):
        values = np.asarray(action, dtype=np.float32).reshape(-1)
        if values.size != self.env.action_space.n:
            raise ValueError(
                f"Expected {self.env.action_space.n} SAC action values, got {values.size}"
            )
        return int(np.argmax(values))
