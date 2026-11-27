"""Phase 2-only instrumentation for the existing Phase 1 trainer implementations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from stable_baselines3.common.callbacks import BaseCallback

from agrirl_env import AgGymEnv
from phase2_enhanced.config import (
    AGRICULTURAL_SUCCESS_THRESHOLDS,
    DATASET_PATH,
    SAMPLE_EFFICIENCY_BUDGET,
    SAMPLE_EFFICIENCY_EVALUATION_EPISODES,
    SAMPLE_EFFICIENCY_EVALUATION_INTERVAL,
    SAMPLE_EFFICIENCY_EVALUATION_SEEDS,
    SAMPLE_EFFICIENCY_TARGET,
)
from phase2_enhanced.evaluation.process_memory import process_memory

DIAGNOSTIC_KEYS = {
    "PPO": {
        "policy_loss": "train/policy_gradient_loss",
        "value_loss": "train/value_loss",
        "entropy_loss": "train/entropy_loss",
        "approx_kl": "train/approx_kl",
        "clip_fraction": "train/clip_fraction",
        "explained_variance": "train/explained_variance",
    },
    "TRPO": {
        "policy_objective": "train/policy_objective",
        "value_loss": "train/value_loss",
        "kl_divergence": "train/kl_divergence_loss",
        "explained_variance": "train/explained_variance",
        "line_search_success": "train/is_line_search_success",
    },
    "DDQN": {
        "q_learning_loss": "train/loss",
    },
}


def _scalar(value: Any) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if pd.notna(result) else None


def _evaluate_checkpoint(model: Any) -> dict[str, float | int]:
    if len(SAMPLE_EFFICIENCY_EVALUATION_SEEDS) != SAMPLE_EFFICIENCY_EVALUATION_EPISODES:
        raise ValueError(
            "The sample-efficiency evaluation seed count must match its episode count."
        )
    env = AgGymEnv(dataset_path=str(DATASET_PATH), mode="eval", seed=0)
    completed = 0
    agricultural_successes = 0
    returns = []
    try:
        for seed in SAMPLE_EFFICIENCY_EVALUATION_SEEDS:
            observation, _ = env.reset(seed=seed)
            episode_return = 0.0
            terminated = truncated = False
            while not (terminated or truncated):
                action, _ = model.predict(observation, deterministic=True)
                observation, reward, terminated, truncated, _ = env.step(int(action))
                episode_return += float(reward)
            final_state = env.state
            episode_completed = truncated and not terminated
            completed += int(episode_completed)
            agricultural_successes += int(
                episode_completed
                and final_state["pest_damage"]
                <= AGRICULTURAL_SUCCESS_THRESHOLDS["maximum_final_pest_damage"]
                and final_state["crop_health"]
                >= AGRICULTURAL_SUCCESS_THRESHOLDS["minimum_final_crop_health"]
            )
            returns.append(episode_return)
    finally:
        env.close()
    return {
        "evaluation_episode_count": SAMPLE_EFFICIENCY_EVALUATION_EPISODES,
        "episode_completion_rate": completed / SAMPLE_EFFICIENCY_EVALUATION_EPISODES,
        "agricultural_success_rate": (
            agricultural_successes / SAMPLE_EFFICIENCY_EVALUATION_EPISODES
        ),
        "mean_episode_return": float(sum(returns) / len(returns)),
    }


def instrumented_training_classes(
    trainer: Any,
    algorithm: str,
    diagnostics_path: Path,
    memory_profile_path: Path,
    checkpoint_evaluations_path: Path,
    *,
    memory_sample_interval: int = 100,
) -> tuple[type, type, dict[str, Any]]:
    """Create runtime subclasses that record metrics without editing trainer files."""
    name = algorithm.upper()
    if name not in DIAGNOSTIC_KEYS:
        raise ValueError(f"No training diagnostic mapping is registered for {name}.")
    if memory_sample_interval < 1:
        raise ValueError("memory_sample_interval must be at least one.")

    algorithm_attribute = {"PPO": "PPO", "TRPO": "TRPO", "DDQN": "DoubleDQN"}[name]
    original_model_class = getattr(trainer, algorithm_attribute)
    original_callback_class = trainer.TrainingLoggerCallback
    captured: dict[str, Any] = {
        "training_diagnostics": [],
        "memory_profile": [],
        "checkpoint_evaluations": [],
    }

    class InstrumentedModel(original_model_class):
        def train(self, *args: Any, **kwargs: Any) -> Any:
            result = super().train(*args, **kwargs)
            logger_values = self.logger.name_to_value
            row: dict[str, Any] = {
                "timestep": int(self.num_timesteps),
                "update": int(getattr(self, "_n_updates", len(captured["training_diagnostics"]) + 1)),
            }
            for output_key, logger_key in DIAGNOSTIC_KEYS[name].items():
                value = _scalar(logger_values.get(logger_key))
                row[output_key] = value
                if name == "PPO" and output_key == "entropy_loss" and value is not None:
                    row["training_entropy"] = -value
            captured["training_diagnostics"].append(row)
            return result

        def _on_step(self) -> Any:
            result = super()._on_step()
            if name == "DDQN" and captured["memory_profile"]:
                latest_sample = captured["memory_profile"][-1]
                if latest_sample["timestep"] == int(self.num_timesteps):
                    latest_sample["exploration_rate"] = float(self.exploration_rate)
                    latest_sample["exploration_timestep"] = int(self.num_timesteps)
            return result

    class InstrumentedCallback(original_callback_class):
        def __init__(self, *args: Any, **kwargs: Any):
            super().__init__(*args, **kwargs)
            self._last_memory_timestep = -memory_sample_interval
            self._next_evaluation_timestep = SAMPLE_EFFICIENCY_EVALUATION_INTERVAL
            self._stop_at_budget = False

        def _on_step(self) -> bool:
            should_continue = super()._on_step()
            for info in self.locals.get("infos", []):
                if "episode" not in info:
                    continue
                final_state = info.get("state", {})
                completed = bool(info.get("TimeLimit.truncated", False))
                agricultural_success = bool(
                    completed
                    and final_state
                    and final_state.get("pest_damage", float("inf"))
                    <= AGRICULTURAL_SUCCESS_THRESHOLDS["maximum_final_pest_damage"]
                    and final_state.get("crop_health", float("-inf"))
                    >= AGRICULTURAL_SUCCESS_THRESHOLDS["minimum_final_crop_health"]
                )
                if self.records and self.records[-1]["episode"] == self.episode_count:
                    self.records[-1].update({
                        "episode_completed": int(completed),
                        "agricultural_success": int(agricultural_success),
                        "final_pest_damage": final_state.get("pest_damage"),
                        "final_crop_health": final_state.get("crop_health"),
                    })

            if self.num_timesteps - self._last_memory_timestep >= memory_sample_interval:
                row: dict[str, Any] = {
                    "timestep": int(self.num_timesteps),
                    **process_memory(),
                }
                exploration_rate = getattr(self.model, "exploration_rate", None)
                if exploration_rate is not None:
                    row["exploration_rate"] = float(exploration_rate)
                    row["exploration_timestep"] = int(self.num_timesteps)
                captured["memory_profile"].append(row)
                self._last_memory_timestep = self.num_timesteps

            while self.num_timesteps >= self._next_evaluation_timestep:
                evaluation = _evaluate_checkpoint(self.model)
                captured["checkpoint_evaluations"].append({
                    "timestep": int(self._next_evaluation_timestep),
                    **evaluation,
                })
                self._next_evaluation_timestep += SAMPLE_EFFICIENCY_EVALUATION_INTERVAL

            if self.num_timesteps >= SAMPLE_EFFICIENCY_BUDGET:
                self._stop_at_budget = True
                return False
            return should_continue

        def _on_training_end(self) -> None:
            if captured["memory_profile"]:
                captured["memory_profile"].append({
                    "timestep": int(self.num_timesteps),
                    **process_memory(),
                    **(
                        {
                            "exploration_rate": float(self.model.exploration_rate),
                            "exploration_timestep": int(self.num_timesteps),
                        }
                        if getattr(self.model, "exploration_rate", None) is not None
                        else {}
                    ),
                })
            super()._on_training_end()

    def persist() -> None:
        diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(captured["training_diagnostics"]).to_csv(diagnostics_path, index=False)
        pd.DataFrame(captured["memory_profile"]).to_csv(memory_profile_path, index=False)
        pd.DataFrame(captured["checkpoint_evaluations"]).to_csv(
            checkpoint_evaluations_path, index=False
        )

    # Callers restore these module attributes in a finally block after training.
    setattr(trainer, algorithm_attribute, InstrumentedModel)
    trainer.TrainingLoggerCallback = InstrumentedCallback
    captured["persist"] = persist
    captured["original_model_class"] = original_model_class
    captured["original_callback_class"] = original_callback_class
    return InstrumentedModel, InstrumentedCallback, captured


def add_training_artifact_summary(
    summary_path: Path,
    captured: dict[str, Any],
    *,
    diagnostics_path: Path,
    memory_profile_path: Path,
    checkpoint_evaluations_path: Path,
) -> None:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    memory_rows = captured["memory_profile"]
    evaluations = captured["checkpoint_evaluations"]
    training_log_path = summary_path.parent.parent / "logs" / "training_log.csv"
    if training_log_path.is_file():
        episodes = pd.read_csv(training_log_path)
        if {"episode", "agricultural_success"}.issubset(episodes.columns):
            episodes["agricultural_success_rate_50"] = episodes[
                "agricultural_success"
            ].rolling(50, min_periods=1).mean()
            episodes.to_csv(training_log_path, index=False)
    target_evaluations = [
        row for row in evaluations
        if row["agricultural_success_rate"] >= SAMPLE_EFFICIENCY_TARGET
    ]
    summary.update({
        "training_diagnostics_path": str(diagnostics_path),
        "training_memory_profile_path": str(memory_profile_path),
        "training_checkpoint_evaluations_path": str(checkpoint_evaluations_path),
        "process_memory_peak_working_set_bytes": max(
            (row["peak_working_set_bytes"] for row in memory_rows), default=None
        ),
        "sample_efficiency_target_agricultural_success_rate": SAMPLE_EFFICIENCY_TARGET,
        "sample_efficiency_budget_steps": SAMPLE_EFFICIENCY_BUDGET,
        "sample_efficiency_evaluation_episodes": SAMPLE_EFFICIENCY_EVALUATION_EPISODES,
        "environment_steps_to_sample_efficiency_target": (
            min(row["timestep"] for row in target_evaluations)
            if target_evaluations else None
        ),
        "sample_efficiency_target_reached": bool(target_evaluations),
        "sample_efficiency_checkpoints": len(evaluations),
        "actual_training_environment_steps": (
            int(memory_rows[-1]["timestep"]) if memory_rows else None
        ),
    })
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
