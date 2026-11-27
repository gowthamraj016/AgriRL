"""Build a three-algorithm comparison from the saved Phase 2 multi-seed results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from phase2_enhanced.config import OUTPUT_ROOT

ALGORITHMS = ("PPO", "TRPO", "DDQN")
COLORS = {"PPO": "#3478a8", "TRPO": "#e18b35", "DDQN": "#3c8c59"}
MULTI_SEED_DIR = OUTPUT_ROOT / "multi_seed"
COMPARISON_DIR = OUTPUT_ROOT / "algorithm_comparison"
TRAINING_BUDGET = 60_000
AGRICULTURAL_SUCCESS_TARGET = 80.0
DIAGNOSTIC_COLUMNS = {
    "PPO": ("value_loss", "PPO value-function loss"),
    "TRPO": ("value_loss", "TRPO value-function loss"),
    "DDQN": ("q_learning_loss", "DDQN Q-learning loss"),
}


def _read_sources() -> tuple[pd.DataFrame, dict[str, list[pd.DataFrame]], dict[str, list[pd.DataFrame]]]:
    per_seed_frames = []
    checkpoints: dict[str, list[pd.DataFrame]] = {algorithm: [] for algorithm in ALGORITHMS}
    diagnostics: dict[str, list[pd.DataFrame]] = {algorithm: [] for algorithm in ALGORITHMS}

    for algorithm in ALGORITHMS:
        algorithm_key = algorithm.lower()
        per_seed_path = MULTI_SEED_DIR / f"{algorithm_key}_multi_seed.csv"
        if not per_seed_path.is_file():
            raise FileNotFoundError(f"Multi-seed results not found: {per_seed_path}")
        frame = pd.read_csv(per_seed_path)
        if "algorithm" not in frame or "training_seed" not in frame:
            raise ValueError(f"Multi-seed results lack algorithm/seed columns: {per_seed_path}")
        frame["algorithm"] = algorithm
        per_seed_frames.append(frame)

        for seed in sorted(frame["training_seed"].astype(int).unique()):
            run_dir = MULTI_SEED_DIR / f"training_seed_{seed}" / algorithm_key
            summary_path = run_dir / "results" / "training_summary.json"
            if not summary_path.is_file():
                raise FileNotFoundError(f"Training summary not found: {summary_path}")
            summary = json.loads(summary_path.read_text(encoding="utf-8"))

            checkpoint_reference = Path(summary["training_checkpoint_evaluations_path"])
            checkpoint_path = checkpoint_reference
            if not checkpoint_path.is_file():
                checkpoint_path = run_dir / "results" / checkpoint_reference.name
            if not checkpoint_path.is_file():
                raise FileNotFoundError(f"Checkpoint evaluations not found: {checkpoint_path}")
            checkpoint = pd.read_csv(checkpoint_path)
            required_checkpoint_columns = {
                "timestep", "agricultural_success_rate", "mean_episode_return",
            }
            if not required_checkpoint_columns.issubset(checkpoint.columns):
                raise ValueError(f"Checkpoint evaluation columns are missing: {checkpoint_path}")
            checkpoint["training_seed"] = seed
            checkpoints[algorithm].append(checkpoint)

            diagnostic_reference = Path(summary["training_diagnostics_path"])
            diagnostic_path = diagnostic_reference
            if not diagnostic_path.is_file():
                diagnostic_path = run_dir / "diagnostics" / diagnostic_reference.name
            if not diagnostic_path.is_file():
                raise FileNotFoundError(f"Training diagnostics not found: {diagnostic_path}")
            diagnostic = pd.read_csv(diagnostic_path)
            loss_column, _ = DIAGNOSTIC_COLUMNS[algorithm]
            if not {"timestep", loss_column}.issubset(diagnostic.columns):
                raise ValueError(f"Optimizer diagnostic columns are missing: {diagnostic_path}")
            diagnostic["training_seed"] = seed
            diagnostics[algorithm].append(diagnostic)

    per_seed = pd.concat(per_seed_frames, ignore_index=True)
    seed_sets = {
        algorithm: set(per_seed.loc[per_seed["algorithm"] == algorithm, "training_seed"])
        for algorithm in ALGORITHMS
    }
    if any(seeds != seed_sets[ALGORITHMS[0]] for seeds in seed_sets.values()):
        raise ValueError(f"Algorithms do not share the same training seeds: {seed_sets}")
    return per_seed, checkpoints, diagnostics


def _summary(per_seed: pd.DataFrame, metric: str) -> tuple[list[float], list[float]]:
    means = []
    deviations = []
    for algorithm in ALGORITHMS:
        values = pd.to_numeric(
            per_seed.loc[per_seed["algorithm"] == algorithm, metric], errors="coerce"
        ).dropna()
        means.append(float(values.mean()) if not values.empty else np.nan)
        deviations.append(
            float(values.std(ddof=1)) if len(values) > 1
            else (0.0 if len(values) == 1 else np.nan)
        )
    return means, deviations


def _save(fig: plt.Figure, filename: str) -> None:
    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(COMPARISON_DIR / filename, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_checkpoint_curve(
    checkpoints: dict[str, list[pd.DataFrame]],
    *,
    metric: str,
    title: str,
    ylabel: str,
    filename: str,
    percent: bool = False,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    for algorithm in ALGORITHMS:
        frame = pd.concat(checkpoints[algorithm], ignore_index=True)
        if percent:
            frame[metric] = frame[metric] * 100.0
        stats = frame.groupby("timestep")[metric].agg(["mean", "std"]).sort_index()
        stats["std"] = stats["std"].fillna(0)
        x = stats.index.to_numpy(dtype=float)
        mean = stats["mean"].to_numpy(dtype=float)
        deviation = stats["std"].to_numpy(dtype=float)
        ax.plot(x, mean, color=COLORS[algorithm], label=algorithm, linewidth=2)
        ax.fill_between(
            x, mean - deviation, mean + deviation,
            color=COLORS[algorithm], alpha=0.16,
        )
    ax.set_title(title)
    ax.set_xlabel("Training environment steps")
    ax.set_ylabel(ylabel)
    ax.set_xlim(left=0, right=TRAINING_BUDGET)
    if percent:
        ax.set_ylim(0, 100)
    ax.grid(alpha=0.25)
    ax.legend(title="Algorithm")
    _save(fig, filename)


def _plot_optimizer_losses(diagnostics: dict[str, list[pd.DataFrame]]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, algorithm in zip(axes, ALGORITHMS):
        column, label = DIAGNOSTIC_COLUMNS[algorithm]
        runs = diagnostics[algorithm]
        first_step = max(float(frame["timestep"].min()) for frame in runs)
        last_step = min(float(frame["timestep"].max()) for frame in runs)
        grid = np.linspace(first_step, last_step, 200)
        traces = []
        for frame in runs:
            ordered = frame.sort_values("timestep")
            ordered["step_bin"] = (ordered["timestep"] // 3000).astype(int)
            smoothed = ordered.groupby("step_bin").agg(
                timestep=("timestep", "mean"),
                loss=(column, "mean"),
            )
            trace = np.interp(
                grid,
                smoothed["timestep"].to_numpy(dtype=float),
                smoothed["loss"].to_numpy(dtype=float),
            )
            traces.append(trace)
            ax.plot(grid, trace, color=COLORS[algorithm], alpha=0.23, linewidth=0.8)
        values = np.asarray(traces)
        mean = values.mean(axis=0)
        deviation = values.std(axis=0, ddof=1) if len(values) > 1 else np.zeros_like(mean)
        ax.plot(grid, mean, color=COLORS[algorithm], linewidth=2.2, label="Across-seed mean")
        ax.fill_between(
            grid, mean - deviation, mean + deviation,
            color=COLORS[algorithm], alpha=0.18,
        )
        ax.set_title(algorithm)
        ax.set_xlabel("Training environment steps")
        ax.set_ylabel(label)
        ax.grid(alpha=0.25)
    fig.suptitle("Algorithm-specific optimizer loss (3000-step bins)")
    _save(fig, "optimizer_loss_convergence.png")


def _plot_success_rates(per_seed: pd.DataFrame) -> None:
    metrics = (
        ("episode_completion_rate_pct", "Episode completion"),
        ("agricultural_success_rate_pct", "Agricultural success"),
    )
    x = np.arange(len(ALGORITHMS))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9, 5))
    for offset, (metric, label) in enumerate(metrics):
        means, deviations = _summary(per_seed, metric)
        bars = ax.bar(
            x + (offset - 0.5) * width, means, width,
            yerr=deviations, capsize=4,
            color=("#a9c5d8", "#75a982")[offset],
            label=label,
        )
        ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8)
    ax.set_xticks(x, ALGORITHMS)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Rate (%)")
    ax.set_title("Evaluation success across independently trained seeds")
    ax.text(
        0.01, 0.02,
        "Agricultural success: episode completes with final pest damage <= 20 "
        "and crop health >= 50.",
        transform=ax.transAxes, fontsize=8, color="#444444",
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    _save(fig, "evaluation_success_rates.png")


def _plot_agricultural_outcomes(per_seed: pd.DataFrame) -> None:
    metrics = (
        ("pest_reduction_pct", "Pest damage reduction"),
        ("crop_health_improvement_pct", "Crop health improvement"),
    )
    x = np.arange(len(ALGORITHMS))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9, 5))
    for offset, (metric, label) in enumerate(metrics):
        means, deviations = _summary(per_seed, metric)
        bars = ax.bar(
            x + (offset - 0.5) * width, means, width,
            yerr=deviations, capsize=4,
            color=("#8ebc8d", "#e2b45a")[offset],
            label=label,
        )
        ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8)
    ax.set_xticks(x, ALGORITHMS)
    ax.set_ylabel("Mean change (%)")
    ax.set_title("Agricultural outcomes across independently trained seeds")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    _save(fig, "agricultural_outcomes.png")


def _plot_training_efficiency(per_seed: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    metrics = (
        ("training_duration_seconds", "Training duration (seconds)"),
        ("training_memory_peak_working_set_bytes", "Peak training memory (MiB)"),
    )
    x = np.arange(len(ALGORITHMS))
    for ax, (metric, title) in zip(axes, metrics):
        means, deviations = _summary(per_seed, metric)
        if metric.endswith("_bytes"):
            means = [value / (1024**2) for value in means]
            deviations = [value / (1024**2) for value in deviations]
        bars = ax.bar(
            x, means, yerr=deviations, capsize=4,
            color=[COLORS[algorithm] for algorithm in ALGORITHMS],
        )
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
        ax.set_xticks(x, ALGORITHMS)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Training resource use (mean ± SD across training seeds)")
    _save(fig, "training_efficiency.png")


def _plot_sample_efficiency(per_seed: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.8))
    y_positions = {algorithm: index for index, algorithm in enumerate(ALGORITHMS)}
    for algorithm in ALGORITHMS:
        rows = per_seed[per_seed["algorithm"] == algorithm].sort_values("training_seed")
        values = pd.to_numeric(rows["sample_efficiency_steps"], errors="coerce")
        reached = values.dropna()
        if reached.empty:
            ax.text(
                TRAINING_BUDGET * 0.52, y_positions[algorithm],
                f"Not reached by {TRAINING_BUDGET:,} steps (0/{len(rows)} seeds)",
                va="center", color="#666666", fontsize=9,
            )
        else:
            offsets = np.linspace(-0.12, 0.12, len(reached))
            for offset, (seed, steps) in zip(offsets, reached.items()):
                ax.scatter(
                    steps, y_positions[algorithm] + offset,
                    color=COLORS[algorithm], s=55, zorder=3,
                )
                ax.annotate(
                    f"{int(steps):,} (seed {int(rows.loc[seed, 'training_seed'])})",
                    (steps, y_positions[algorithm] + offset),
                    xytext=(5, 0), textcoords="offset points", va="center", fontsize=8,
                )
    ax.axvline(TRAINING_BUDGET, color="#777777", linestyle="--", linewidth=1)
    ax.set_xlim(0, TRAINING_BUDGET * 1.38)
    ax.set_yticks(range(len(ALGORITHMS)), ALGORITHMS)
    ax.set_ylim(len(ALGORITHMS) - 0.5, -0.5)
    ax.set_xlabel("Environment steps to first 80% agricultural success checkpoint")
    ax.set_title("Sample efficiency (10 fixed evaluation episodes per checkpoint)")
    ax.grid(axis="x", alpha=0.25)
    _save(fig, "sample_efficiency.png")


def _write_comparison_csv(per_seed: pd.DataFrame) -> pd.DataFrame:
    metrics = (
        ("evaluation_mean_reward", "Mean evaluation return", "reward"),
        ("episode_completion_rate_pct", "Episode completion rate", "%"),
        ("agricultural_success_rate_pct", "Agricultural success rate", "%"),
        ("pest_reduction_pct", "Pest damage reduction", "%"),
        ("crop_health_improvement_pct", "Crop health improvement", "%"),
        ("treatment_intensity", "Mean treatment intensity", "action index (0-3)"),
        ("training_duration_seconds", "Training duration", "seconds"),
        ("training_memory_peak_working_set_bytes", "Peak training memory", "bytes"),
        ("sample_efficiency_steps", "Steps to 80% agricultural success", "environment steps"),
    )
    rows = []
    for source, label, unit in metrics:
        row: dict[str, object] = {"metric": label, "unit": unit}
        for algorithm in ALGORITHMS:
            means, deviations = _summary(per_seed, source)
            index = ALGORITHMS.index(algorithm)
            row[f"{algorithm}_mean"] = means[index]
            row[f"{algorithm}_std"] = deviations[index]
        rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(COMPARISON_DIR / "evaluation_matrix.csv", index=False)
    return result


def _matrix_display(per_seed: pd.DataFrame, metric: str, decimals: int, suffix: str) -> list[str]:
    means, deviations = _summary(per_seed, metric)
    displayed = []
    for mean, deviation in zip(means, deviations):
        if np.isnan(mean):
            displayed.append("Not reached")
        else:
            displayed.append(f"{mean:.{decimals}f} ± {deviation:.{decimals}f}{suffix}")
    return displayed


def _plot_evaluation_matrix(per_seed: pd.DataFrame) -> None:
    rows = [
        ("Mean evaluation return", _matrix_display(per_seed, "evaluation_mean_reward", 1, "")),
        ("Episode completion rate", _matrix_display(per_seed, "episode_completion_rate_pct", 1, "%")),
        ("Agricultural success rate", _matrix_display(per_seed, "agricultural_success_rate_pct", 1, "%")),
        ("Pest damage reduction", _matrix_display(per_seed, "pest_reduction_pct", 1, "%")),
        ("Crop health improvement", _matrix_display(per_seed, "crop_health_improvement_pct", 1, "%")),
        ("Treatment intensity (0-3)", _matrix_display(per_seed, "treatment_intensity", 2, "")),
        ("Training duration (seconds)", _matrix_display(per_seed, "training_duration_seconds", 1, "")),
    ]
    memory = _matrix_display(
        per_seed.assign(
            training_memory_mib=per_seed["training_memory_peak_working_set_bytes"] / (1024**2)
        ),
        "training_memory_mib", 1, "",
    )
    rows.append(("Peak training memory (MiB)", memory))
    steps = _matrix_display(per_seed, "sample_efficiency_steps", 0, "")
    rows.append(("Steps to 80% agricultural success", steps))

    fig, ax = plt.subplots(figsize=(12, 5.8))
    ax.axis("off")
    table = ax.table(
        cellText=[[label, *values] for label, values in rows],
        colLabels=["Evaluation metric", *ALGORITHMS],
        cellLoc="center",
        colLoc="center",
        loc="center",
        colWidths=[0.39, 0.20, 0.20, 0.20],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.55)
    for (row, column), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#234b37")
            cell.set_text_props(color="white", weight="bold")
        elif column == 0:
            cell.set_facecolor("#e8efe9")
            cell.set_text_props(ha="left", weight="bold")
        else:
            cell.set_facecolor("#f8faf8" if row % 2 else "#eef4ef")
    ax.set_title(
        "PPO vs TRPO vs DDQN — evaluation matrix (mean ± SD across 3 training seeds)",
        pad=18, fontsize=12, weight="bold",
    )
    fig.text(
        0.02, 0.015,
        "10 evaluation episodes per training seed. Agricultural success requires completion, "
        "final pest damage <= 20, and final crop health >= 50. "
        "Sample efficiency target: 80% agricultural success by a 60,000-step budget.",
        fontsize=8, color="#444444",
    )
    _save(fig, "evaluation_matrix.png")


def _write_readme() -> None:
    text = """# PPO / TRPO / DDQN comparison graphs

These figures summarize the **saved Phase 2 multi-seed runs** (training seeds 42, 123, and 2026), not a new training run. Each trained checkpoint was evaluated on 10 episodes using evaluation seed 515.

## Files

- `training_reward_convergence.png` — checkpoint mean episode return by environment steps; shaded band is standard deviation across training seeds.
- `agricultural_success_convergence.png` — agricultural success at each training checkpoint; the dashed line is the configured 80% target.
- `optimizer_loss_convergence.png` — PPO value loss, TRPO value loss, and DDQN Q-learning loss, averaged in 3000-step bins. These are algorithm-specific objectives and should not be compared as if they were the same loss.
- `evaluation_success_rates.png` — episode completion and agricultural success rates.
- `agricultural_outcomes.png` — pest reduction and crop-health improvement.
- `training_efficiency.png` — training duration and peak training memory.
- `sample_efficiency.png` — first checkpoint reaching the 80% agricultural-success target, or not reached within 60,000 training steps.
- `evaluation_matrix.png` and `evaluation_matrix.csv` — side-by-side numeric comparison; reported values are mean ± standard deviation across training seeds.

## Metric definitions

- **Episode completion:** reached the 25-step horizon without crop-health-collapse termination. Completion alone is not agricultural success.
- **Agricultural success:** a completed episode with final pest damage <= 20 and final crop health >= 50.
- **Sample efficiency:** first 5,000-step training checkpoint at which at least 8 of 10 fixed-seed evaluation episodes meet the agricultural-success definition; maximum budget is 60,000 steps.
- **Agricultural outcomes and treatment intensity:** averages recorded by the existing Phase 2 evaluator for each separate trained checkpoint.
- **Uncertainty bands/error bars:** standard deviation across the three independently trained seeds, not a confidence interval.

The supplied evaluation-metrics PDF is image-only in this workspace. The charts therefore use the metric definitions implemented and reported by Phase 2 (`evaluation/agricultural_metrics.py`, `config.py`, and `outputs/reports/evaluation_report.md`). No missing PPO/TRPO sample-efficiency result is imputed: those runs are marked as not reaching the target within budget.

## Rebuild

Run from the AgriRL project directory:

```powershell
python -m phase2_enhanced.visualization.algorithm_comparison
```
"""
    (COMPARISON_DIR / "README.md").write_text(text, encoding="utf-8")


def main() -> None:
    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
    per_seed, checkpoints, diagnostics = _read_sources()
    _write_comparison_csv(per_seed)
    _plot_checkpoint_curve(
        checkpoints,
        metric="mean_episode_return",
        title="Evaluation reward during training (mean ± SD across training seeds)",
        ylabel="Mean episode return",
        filename="training_reward_convergence.png",
    )
    _plot_checkpoint_curve(
        checkpoints,
        metric="agricultural_success_rate",
        title="Agricultural success during training (mean ± SD across training seeds)",
        ylabel="Agricultural success (%)",
        filename="agricultural_success_convergence.png",
        percent=True,
    )
    _plot_optimizer_losses(diagnostics)
    _plot_success_rates(per_seed)
    _plot_agricultural_outcomes(per_seed)
    _plot_training_efficiency(per_seed)
    _plot_sample_efficiency(per_seed)
    _plot_evaluation_matrix(per_seed)
    _write_readme()
    print(f"Generated comparison charts and matrix in: {COMPARISON_DIR}")


if __name__ == "__main__":
    main()
