"""Stateful one-episode controller using the real AgGymEnv and model."""

from typing import Any

import numpy as np

from agrirl_env import AgGymEnv
from phase2_enhanced.config import ACTION_NAMES, DATASET_PATH
from phase2_enhanced.demo.model_loader import load_model


class SimulationController:
    def __init__(self, algorithm: str, seed: int = 42):
        self.algorithm = algorithm.upper()
        self.seed = seed
        self.env = AgGymEnv(dataset_path=str(DATASET_PATH), mode="eval", seed=seed)
        self.model = load_model(self.algorithm)
        self.observation: np.ndarray | None = None
        self.done = False
        self.history: list[dict[str, Any]] = []
        self.initial_state: dict[str, float] | None = None

    def reset(self, initial_state: dict[str, float] | None = None) -> dict[str, Any]:
        self.initial_state = dict(initial_state) if initial_state is not None else None
        options = {"initial_state": self.initial_state} if self.initial_state is not None else None
        self.observation, info = self.env.reset(seed=self.seed, options=options)
        self.done = False
        self.history = []
        return info["state_dict"].copy()

    def step(self) -> dict[str, Any]:
        if self.observation is None:
            raise RuntimeError("Reset the simulation before stepping.")
        if self.done:
            raise RuntimeError("Episode is complete; reset before stepping again.")
        previous = self.env.state.copy()
        action_value, _ = self.model.predict(self.observation, deterministic=True)
        action = int(np.asarray(action_value).item())
        next_observation, reward, terminated, truncated, info = self.env.step(action)
        self.observation = next_observation
        self.done = bool(terminated or truncated)
        record = {
            "algorithm": self.algorithm, "step": int(info["step"]),
            "action": action, "action_name": ACTION_NAMES[action], "reward": float(reward),
            "previous_state": previous, "state": dict(info["state"]),
            "treatment_cost": float(info["treatment_cost"]),
            "pest_control_benefit": float(info["pest_control_benefit"]),
            "crop_health_benefit": float(info["crop_health_benefit"]),
            "excessive_penalty": float(info["excessive_penalty"]),
            "untreated_penalty": float(info["untreated_penalty"]),
            "terminated": bool(terminated), "truncated": bool(truncated),
        }
        self.history.append(record)
        return record

    def run_episode(self) -> list[dict[str, Any]]:
        if self.observation is None:
            raise RuntimeError("Reset the simulation before running.")
        while not self.done:
            self.step()
        return self.history

    def close(self) -> None:
        self.env.close()
