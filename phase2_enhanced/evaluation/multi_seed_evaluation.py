"""Aggregate genuinely separate trained checkpoints across training seeds."""

from pathlib import Path
from typing import Any

import pandas as pd

from phase2_enhanced.config import OUTPUT_ROOT
from phase2_enhanced.evaluation.common_evaluator import evaluate_algorithm


def run_multi_seed(
    algorithm: str,
    model_paths: dict[int, Path],
    seeds: tuple[int, ...] = (42, 123, 2026),
    episodes: int = 10,
    evaluation_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    missing = [seed for seed in seeds if seed not in model_paths]
    if missing:
        raise ValueError(
            "Cross-training-seed analysis requires a distinct checkpoint for each seed; "
            f"missing mappings for {missing}."
        )
    resolved_paths = [Path(model_paths[seed]).resolve() for seed in seeds]
    if len(set(resolved_paths)) != len(resolved_paths):
        raise ValueError("Each training seed must map to a distinct checkpoint file.")
    output = OUTPUT_ROOT / "multi_seed"
    output.mkdir(parents=True, exist_ok=True)
    summaries = []
    episode_frames = []
    for training_seed in seeds:
        frame, _, summary = evaluate_algorithm(
            algorithm,
            episodes=episodes,
            seed=evaluation_seed,
            model_path=Path(model_paths[training_seed]),
            output_dir=output / algorithm.lower() / f"training_seed_{training_seed}",
        )
        frame.insert(0, "training_seed", training_seed)
        episode_frames.append(frame)
        training_updates = summary["training"].get("training_diagnostics", [])
        latest_update = training_updates[-1] if training_updates else {}
        summaries.append({
            "algorithm": algorithm.upper(),
            "training_seed": training_seed,
            "evaluation_seed": evaluation_seed,
            "model_path": str(Path(model_paths[training_seed]).resolve()),
            "evaluation_mean_reward": summary["mean_episode_reward"],
            "evaluation_reward_std": summary["std_episode_reward"],
            "evaluation_success_rate_pct": summary["success_rate_pct"],
            "episode_completion_rate_pct": summary["episode_completion_rate_pct"],
            "agricultural_success_rate_pct": summary["agricultural_success_rate_pct"],
            "sample_efficiency_steps": summary["sample_efficiency"]["environment_steps_to_target"],
            "mean_successful_episode_length": summary["mean_successful_episode_length"],
            "mean_final_pest_damage": summary["mean_final_pest_damage"],
            "mean_final_crop_health": summary["mean_final_crop_health"],
            "training_duration_seconds": summary["training_duration_seconds"],
            "training_memory_peak_working_set_bytes": (
                summary["training_memory_peak_working_set_bytes"]
            ),
            "inference_working_set_mean_bytes": summary["inference_working_set_mean_bytes"],
            "training_diagnostics_available": summary["training"][
                "training_diagnostics_available"
            ],
            **{
                f"latest_training_{key}": latest_update.get(key)
                for key in (
                    "policy_loss", "value_loss", "training_entropy", "approx_kl",
                    "clip_fraction", "explained_variance", "policy_objective",
                    "kl_divergence", "line_search_success", "q_learning_loss",
                )
            },
            "pest_reduction_pct": summary["mean_pest_damage_reduction_pct"],
            "crop_health_improvement_pct": summary["mean_crop_health_improvement_pct"],
            "treatment_intensity": summary["mean_average_treatment_intensity"],
        })
    per_seed = pd.DataFrame(summaries)
    aggregate = per_seed.select_dtypes(include="number").drop(
        columns=["training_seed", "evaluation_seed"], errors="ignore"
    ).agg(["mean", "std"]).transpose().reset_index()
    aggregate.columns = ["metric", "mean_across_training_seeds", "std_across_training_seeds"]
    per_seed.to_csv(output / f"{algorithm.lower()}_multi_seed.csv", index=False)
    aggregate.to_csv(output / f"{algorithm.lower()}_multi_seed_summary.csv", index=False)
    pd.concat(episode_frames, ignore_index=True).to_csv(output / f"{algorithm.lower()}_multi_seed_episodes.csv", index=False)
    return per_seed, aggregate
