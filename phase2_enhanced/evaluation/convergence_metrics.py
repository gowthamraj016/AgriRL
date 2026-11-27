"""Training-convergence information from existing Phase 1 logs."""

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from phase2_enhanced.config import (
    SAMPLE_EFFICIENCY_BUDGET,
    SAMPLE_EFFICIENCY_TARGET,
)


def _records_with_nulls(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return frame.astype(object).where(pd.notna(frame), None).to_dict(orient="records")


def load_training_diagnostics(
    algorithm: str,
    log_path: Path,
    summary_path: Path,
    include_log: bool = True,
    diagnostics_path: Path | None = None,
    memory_profile_path: Path | None = None,
    checkpoint_evaluations_path: Path | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "training_log_available": False,
        "training_summary_available": False,
        "training_duration_seconds": None,
        "training_episodes_completed": None,
        "training_value_loss_available": False,
        "training_explained_variance_available": False,
        "training_policy_loss_available": False,
        "training_entropy_loss_available": False,
        "training_approx_kl_available": False,
        "training_clip_fraction_available": False,
        "training_log": [],
        "training_diagnostics_available": False,
        "training_diagnostics": [],
        "training_memory_profile_available": False,
        "training_memory_profile": [],
        "checkpoint_evaluations_available": False,
        "checkpoint_evaluations": [],
    }
    if log_path.is_file():
        frame = pd.read_csv(log_path)
        if {"timestep", "episode", "reward"}.issubset(frame.columns):
            if "reward_moving_avg" not in frame.columns:
                frame["reward_moving_avg"] = frame["reward"].rolling(25, min_periods=1).mean()
            result["training_log_available"] = True
            result["training_value_loss_available"] = "value_loss" in frame.columns
            result["training_explained_variance_available"] = "explained_variance" in frame.columns
            result["training_policy_loss_available"] = "policy_loss" in frame.columns
            result["training_entropy_loss_available"] = "entropy_loss" in frame.columns
            result["training_approx_kl_available"] = "approx_kl" in frame.columns
            result["training_clip_fraction_available"] = "clip_fraction" in frame.columns
            if include_log:
                result["training_log"] = _records_with_nulls(frame)
    if diagnostics_path is not None and diagnostics_path.is_file():
        frame = pd.read_csv(diagnostics_path)
        if not frame.empty:
            result["training_diagnostics_available"] = True
            result["training_diagnostics"] = _records_with_nulls(frame)
            for key, column in (
                ("training_policy_loss_available", "policy_loss"),
                ("training_value_loss_available", "value_loss"),
                ("training_entropy_available", "training_entropy"),
                ("training_approx_kl_available", "approx_kl"),
                ("training_clip_fraction_available", "clip_fraction"),
                ("training_explained_variance_available", "explained_variance"),
                ("training_trpo_kl_available", "kl_divergence"),
                ("training_trpo_critic_available", "value_loss"),
            ):
                if column in frame:
                    result[key] = bool(frame[column].notna().any())
            if not include_log:
                result["training_diagnostics"] = []
    if memory_profile_path is not None and memory_profile_path.is_file():
        frame = pd.read_csv(memory_profile_path)
        if not frame.empty:
            result["training_memory_profile_available"] = True
            result["training_peak_working_set_bytes"] = int(
                frame["peak_working_set_bytes"].max()
            )
            result["training_memory_profile"] = (
                _records_with_nulls(frame) if include_log else []
            )
            if "exploration_rate" in frame:
                timestep_column = (
                    "exploration_timestep"
                    if "exploration_timestep" in frame.columns
                    else "timestep"
                )
                schedule = frame[
                    [timestep_column, "exploration_rate"]
                ].dropna().rename(columns={timestep_column: "timestep"})
                result["exploration_schedule_available"] = not schedule.empty
                result["exploration_schedule"] = (
                    schedule.to_dict(orient="records") if include_log else []
                )
    if checkpoint_evaluations_path is not None and checkpoint_evaluations_path.is_file():
        frame = pd.read_csv(checkpoint_evaluations_path)
        if not frame.empty:
            result["checkpoint_evaluations_available"] = True
            result["checkpoint_evaluations"] = _records_with_nulls(frame)
            result["sample_efficiency_target_agricultural_success_rate"] = SAMPLE_EFFICIENCY_TARGET
            result["sample_efficiency_budget_steps"] = SAMPLE_EFFICIENCY_BUDGET
            reached = frame[
                frame["agricultural_success_rate"] >= SAMPLE_EFFICIENCY_TARGET
            ]
            result["environment_steps_to_sample_efficiency_target"] = (
                int(reached["timestep"].min()) if not reached.empty else None
            )
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        result.update({
            "training_summary_available": True,
            "training_duration_seconds": summary.get("elapsed_seconds"),
            "training_episodes_completed": summary.get("episodes_completed"),
            "training_seed": summary.get("seed"),
            "training_timesteps": summary.get("total_timesteps"),
            "training_hyperparameters": summary.get("hyperparameters"),
            "training_algorithm_name": algorithm,
        })
    return result


def steps_to_target(
    timesteps: list[int],
    metric_values: list[float],
    target: float,
) -> int | None:
    if len(timesteps) != len(metric_values):
        raise ValueError("timesteps and metric_values must have the same length.")
    if any(step < 0 for step in timesteps):
        raise ValueError("timesteps must be non-negative.")
    if any(not math.isfinite(float(value)) for value in metric_values):
        raise ValueError("metric_values must be finite numeric values.")
    for step, value in zip(timesteps, metric_values):
        if value >= target:
            return int(step)
    return None
