"""Persist a concise, data-backed summary of a Phase 2 evaluation."""

import json
from pathlib import Path
from typing import Any

import pandas as pd

from phase2_enhanced.config import OUTPUT_ROOT
from phase2_enhanced.evaluation.comparison import build_comparison


def _markdown_table(table: pd.DataFrame) -> str:
    if table.empty:
        return "No evaluation data available."
    columns = list(table.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    lines.extend(
        "| " + " | ".join("" if pd.isna(value) else str(value) for value in row) + " |"
        for row in table.itertuples(index=False, name=None)
    )
    return "\n".join(lines)


def generate_report(summaries: dict[str, dict[str, Any]]) -> tuple[Path, Path]:
    directory = OUTPUT_ROOT / "reports"
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / "evaluation_report.json"
    json_path.write_text(json.dumps(summaries, indent=2, allow_nan=False), encoding="utf-8")
    table = build_comparison(summaries)
    markdown_table = _markdown_table(table)
    lines = [
        "# AgriRL Phase 2 Evaluation Report", "",
        "Results below are measured by deterministic rollouts in the existing AgGymEnv. "
        "No overall winner is declared; reward, crop outcomes, pest control, and treatment intensity "
        "represent distinct trade-offs.", "",
    ]
    if summaries:
        first = next(iter(summaries.values()))
        thresholds = first.get("agricultural_success_thresholds", {})
        lines.extend([
            f"Evaluation seed: {first.get('seed')}; episodes per algorithm: {first.get('episodes')}.",
            (
                "Episode completion means reaching the 25-step horizon without crop-health-collapse "
                "termination. Agricultural success additionally requires final pest damage "
                f"≤{thresholds.get('maximum_final_pest_damage')} and final crop health "
                f"≥{thresholds.get('minimum_final_crop_health')}."
            ),
            "Sample efficiency is measured during training at 5,000-step checkpoints against "
            "80% agricultural success over 10 fixed evaluation episodes, with a 60,000-step budget.",
            "",
        ])
    lines.extend([markdown_table, ""])
    seed_columns = [
        "algorithm", "training_seed", "evaluation_mean_reward",
        "episode_completion_rate_pct", "agricultural_success_rate_pct",
        "sample_efficiency_steps", "training_duration_seconds",
        "training_memory_peak_working_set_bytes",
        "latest_training_policy_loss", "latest_training_value_loss",
        "latest_training_training_entropy", "latest_training_approx_kl",
        "latest_training_clip_fraction", "latest_training_explained_variance",
        "latest_training_policy_objective", "latest_training_kl_divergence",
        "latest_training_q_learning_loss",
    ]
    seed_frames = []
    for algorithm in ("ppo", "trpo", "ddqn"):
        path = OUTPUT_ROOT / "multi_seed" / f"{algorithm}_multi_seed.csv"
        if path.is_file():
            seed_frames.append(pd.read_csv(path))
    if seed_frames:
        seed_table = pd.concat(seed_frames, ignore_index=True)
        if "sample_efficiency_steps" in seed_table.columns:
            seed_table["sample_efficiency_steps"] = seed_table[
                "sample_efficiency_steps"
            ].fillna("Not reached")
        present_columns = [column for column in seed_columns if column in seed_table.columns]
        lines.extend([
            "## Independent training-seed validation",
            "",
            "Each row is a separately trained checkpoint evaluated on the same held-out episode seeds "
            "for its algorithm. Diagnostics are the final captured training update. Blank diagnostic "
            "cells mean the metric is not exposed by that algorithm; “Not reached” in the sample-efficiency "
            "column means the target was not attained within the common training budget.",
            "",
            _markdown_table(seed_table[present_columns]),
            "",
        ])
    report_path = directory / "evaluation_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, report_path
