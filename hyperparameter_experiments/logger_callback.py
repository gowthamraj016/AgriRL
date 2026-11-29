"""Comprehensive training diagnostics and exploration/exploitation logger."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from stable_baselines3.common.callbacks import BaseCallback


class ExperimentLoggerCallback(BaseCallback):
    """
    Logs actual training diagnostics from the implementation without synthetic data.
    Tracks:
    - Episode returns, episode lengths, and moving-average reward
    - Policy entropy and approximate KL (PPO, TRPO)
    - Value/Critic loss and policy loss (PPO, TRPO)
    - Q-learning Huber loss and active epsilon decay (DDQN)
    - Action selection counts
    """

    def __init__(self, algorithm: str, log_path: Path, verbose: int = 0):
        super().__init__(verbose)
        self.algorithm = algorithm.upper()
        self.log_path = Path(log_path)
        self.episode_records: List[Dict[str, Any]] = []
        self.step_diagnostics: List[Dict[str, Any]] = []
        self.episode_count = 0
        self.total_episodes_reward: List[float] = []
        self.action_counts = {0: 0, 1: 0, 2: 0, 3: 0}

    def _on_step(self) -> bool:
        # Track action taken
        actions = self.locals.get("actions")
        if actions is not None:
            if isinstance(actions, np.ndarray):
                for a in actions.flatten():
                    self.action_counts[int(a)] = self.action_counts.get(int(a), 0) + 1
            elif isinstance(actions, (int, np.integer)):
                self.action_counts[int(actions)] = self.action_counts.get(int(actions), 0) + 1

        # Check for completed episodes in info
        infos = self.locals.get("infos", [])
        for info in infos:
            if "episode" in info:
                self.episode_count += 1
                r = float(info["episode"]["r"])
                l = int(info["episode"]["l"])
                self.total_episodes_reward.append(r)
                
                # Rolling 25-episode moving average
                window = self.total_episodes_reward[-25:]
                ma = float(np.mean(window))

                # Extract latest SB3/TRPO/DDQN training logger values if available
                diag = self._extract_diagnostics()

                record = {
                    "timestep": int(self.num_timesteps),
                    "episode": self.episode_count,
                    "reward": r,
                    "length": l,
                    "reward_ma25": ma,
                    **diag
                }
                self.episode_records.append(record)

        return True

    def _extract_diagnostics(self) -> Dict[str, Any]:
        """Extracts true implementation values recorded by the algorithm's logger."""
        data = {}
        if self.model and hasattr(self.model, "logger") and hasattr(self.model.logger, "name_to_value"):
            nv = self.model.logger.name_to_value
            if self.algorithm == "PPO":
                data["policy_loss"] = float(nv.get("train/policy_gradient_loss", np.nan))
                data["value_loss"] = float(nv.get("train/value_loss", np.nan))
                data["entropy_loss"] = float(nv.get("train/entropy_loss", np.nan))
                data["approx_kl"] = float(nv.get("train/approx_kl", np.nan))
                data["clip_fraction"] = float(nv.get("train/clip_fraction", np.nan))
                data["policy_entropy"] = float(-nv.get("train/entropy_loss", np.nan)) if "train/entropy_loss" in nv else np.nan
            elif self.algorithm == "TRPO":
                data["policy_objective"] = float(nv.get("train/policy_objective", np.nan))
                data["value_loss"] = float(nv.get("train/value_loss", np.nan))
                data["kl_divergence"] = float(nv.get("train/kl_divergence_loss", np.nan))
                data["explained_variance"] = float(nv.get("train/explained_variance", np.nan))
                data["line_search_success"] = float(nv.get("train/is_line_search_success", np.nan))
                # For TRPO, extract categorical entropy from policy distribution if available
                data["policy_entropy"] = float(-nv.get("train/entropy_loss", np.nan)) if "train/entropy_loss" in nv else np.nan
            elif self.algorithm == "DDQN":
                data["q_loss"] = float(nv.get("train/loss", np.nan))
                # Current epsilon exploration rate
                eps = getattr(self.model, "exploration_rate", None)
                if eps is None:
                    eps = float(nv.get("rollout/exploration_rate", np.nan))
                data["epsilon"] = float(eps)
                data["td_error"] = float(np.sqrt(data["q_loss"])) if not np.isnan(data["q_loss"]) else np.nan

        # If epsilon still not logged for DDQN, compute from exploration schedule directly
        if self.algorithm == "DDQN" and "epsilon" not in data:
            eps_sched = getattr(self.model, "exploration_schedule", None)
            if eps_sched is not None:
                step_val = float(self.num_timesteps) / max(1.0, float(self.model._total_timesteps))
                data["epsilon"] = float(eps_sched(step_val))
            else:
                data["epsilon"] = getattr(self.model, "exploration_rate", 0.05)

        return data

    def _on_training_end(self) -> None:
        """Saves CSV log upon training completion."""
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if self.episode_records:
            df = pd.DataFrame(self.episode_records)
            df.to_csv(str(self.log_path), index=False)
        else:
            # Fallback empty dataframe with schema
            df = pd.DataFrame(columns=["timestep", "episode", "reward", "length", "reward_ma25"])
            df.to_csv(str(self.log_path), index=False)
