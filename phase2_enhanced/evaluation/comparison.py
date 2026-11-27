"""Comparison-table assembly without winner ranking."""

from pathlib import Path
from typing import Any
import json

import pandas as pd


def build_comparison(summaries: dict[str, dict[str, Any]]) -> pd.DataFrame:
    fields = (
        "mean_episode_reward", "median_episode_reward", "std_episode_reward",
        "minimum_episode_reward", "maximum_episode_reward", "cumulative_reward",
        "mean_episode_reward_ci_95_low", "mean_episode_reward_ci_95_high",
        "mean_moving_average_return", "mean_discounted_episode_return",
        "success_count", "success_rate_pct",
        "episode_completion_count", "episode_completion_rate_pct",
        "agricultural_success_count", "agricultural_success_rate_pct",
        "agricultural_failure_rate_pct",
        "failure_rate_pct", "mean_successful_episode_length",
        "mean_failed_episode_length", "constraint_violation_episode_rate_pct",
        "crop_health_collapse_events_per_1000_steps", "regret",
        "mean_pest_damage_reduction_pct", "mean_crop_health_improvement_pct",
        "mean_average_treatment_intensity", "mean_normalized_treatment_intensity",
        "mean_total_treatment_cost", "mean_treatment_frequency",
        "mean_treatment_changes", "mean_episode_length",
        "mean_absolute_value_estimation_error",
        "evaluation_explained_variance",
        "mean_absolute_td_error", "mean_absolute_bellman_residual",
        "model_parameter_count", "model_file_size_bytes",
        "mean_inference_latency_ms", "median_inference_latency_ms",
        "p95_inference_latency_ms",
        "crop_health_failure_count", "episode_truncation_count",
        "training_duration_seconds", "training_episodes_completed",
        "training_environment_steps",
        "training_memory_peak_working_set_bytes",
        "inference_working_set_mean_bytes", "inference_working_set_peak_bytes",
        "sample_efficiency_target_agricultural_success_rate",
        "environment_steps_to_sample_efficiency_target",
    )
    diagnostic_fields = (
        "policy_loss", "value_loss", "training_entropy", "approx_kl",
        "clip_fraction", "explained_variance", "policy_objective",
        "kl_divergence", "line_search_success", "q_learning_loss",
    )
    rows = []
    for algorithm, summary in summaries.items():
        diagnostics = summary.get("training", {}).get("training_diagnostics", [])
        latest_diagnostics = diagnostics[-1] if diagnostics else {}
        rows.append({
            "algorithm": algorithm,
            "model_path": summary.get("model_path"),
            "seed": summary.get("seed"),
            "episodes": summary.get("episodes"),
            "evaluation_config": json.dumps(summary.get("evaluation_config", {})),
            **{key: summary.get(key) for key in fields},
            **{
                f"latest_training_{key}": latest_diagnostics.get(key)
                for key in diagnostic_fields
            },
        })
    return pd.DataFrame(rows)


def write_comparison(summaries: dict[str, dict[str, Any]], path: Path) -> pd.DataFrame:
    frame = build_comparison(summaries)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return frame
