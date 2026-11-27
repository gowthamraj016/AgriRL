"""Generate static evaluation figures from recorded Phase 2 episodes."""

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from phase2_enhanced.config import OUTPUT_ROOT

PLOT_DIR = OUTPUT_ROOT / "plots"


def _save(fig: plt.Figure, name: str) -> Path:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    path = PLOT_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def generate_evaluation_plots(
    episodes: pd.DataFrame,
    transitions: pd.DataFrame,
    summaries: dict[str, dict[str, Any]],
) -> list[Path]:
    if episodes.empty:
        raise ValueError("Cannot plot empty evaluation episodes.")
    outputs = []
    means = episodes.groupby("algorithm")["episode_reward"].mean()
    fig, ax = plt.subplots(figsize=(8, 4))
    means.plot.bar(ax=ax, color="#3a8f5b", title="Mean episode reward")
    ax.set_ylabel("Reward")
    outputs.append(_save(fig, "mean_reward_comparison.png"))

    fig, ax = plt.subplots(figsize=(8, 4))
    episodes.boxplot(column="episode_reward", by="algorithm", ax=ax, grid=False)
    fig.suptitle("")
    ax.set_title("Episode reward distribution")
    ax.set_ylabel("Reward")
    outputs.append(_save(fig, "reward_distribution.png"))

    for metric, title, filename, labels in (
        ("pest_damage", "Pest damage before versus after", "pest_damage_before_after.png", ("state_pest_damage", "next_state_pest_damage")),
        ("crop_health", "Crop health before versus after", "crop_health_before_after.png", ("state_crop_health", "next_state_crop_health")),
    ):
        initial = episodes.groupby("algorithm")[f"initial_{metric}"].mean()
        final = episodes.groupby("algorithm")[f"final_{metric}"].mean()
        fig, ax = plt.subplots(figsize=(8, 4))
        pd.DataFrame({"Initial": initial, "Final": final}).plot.bar(ax=ax, color=["#9bcf9b", "#31784a"])
        ax.set_title(title)
        ax.set_ylabel("Percent")
        outputs.append(_save(fig, filename))

    distribution = transitions.groupby(["algorithm", "action"]).size().unstack(fill_value=0)
    distribution = distribution.reindex(columns=range(4), fill_value=0)
    fig, ax = plt.subplots(figsize=(9, 4))
    distribution.plot.bar(stacked=True, ax=ax, color=["#d9eee0", "#8ec49e", "#4d9b68", "#25633d"])
    ax.set_title("Treatment action distribution")
    ax.set_ylabel("Transitions")
    outputs.append(_save(fig, "treatment_action_distribution.png"))

    intensity = episodes.groupby("algorithm")["average_treatment_intensity"].mean()
    fig, ax = plt.subplots(figsize=(8, 4))
    intensity.plot.bar(ax=ax, color="#4d9b68", title="Mean treatment intensity (action index 0–3)")
    ax.set_ylabel("Mean action index")
    outputs.append(_save(fig, "treatment_intensity_comparison.png"))

    fig, ax = plt.subplots(figsize=(9, 5))
    has_training_log = False
    for algorithm, summary in summaries.items():
        records = summary.get("training", {}).get("training_log", [])
        if records:
            log = pd.DataFrame(records)
            ax.plot(log["timestep"], log["reward_moving_avg"], label=algorithm)
            has_training_log = True
    if has_training_log:
        ax.legend()
        ax.set_title("Training reward convergence (25-episode rolling mean)")
        ax.set_xlabel("Training timestep")
        ax.set_ylabel("Episode reward")
        outputs.append(_save(fig, "reward_convergence.png"))
    else:
        plt.close(fig)

    performance = episodes.groupby("algorithm")[[
        "pest_damage_reduction_pct", "crop_health_improvement_pct",
        "normalized_treatment_intensity",
    ]].mean()
    fig, ax = plt.subplots(figsize=(10, 5))
    performance.plot.bar(ax=ax, color=["#31784a", "#8ec49e", "#d9a441"])
    ax.set_title("Agricultural performance trade-offs")
    ax.set_ylabel("Percent / normalized intensity")
    outputs.append(_save(fig, "agricultural_performance_summary.png"))
    return outputs


def generate_robustness_plot(results: pd.DataFrame) -> Path:
    if results.empty:
        raise ValueError("Cannot plot empty robustness results.")
    pivot = results.pivot_table(
        index="scenario", columns="algorithm", values="episode_reward", aggfunc="mean"
    )
    fig, ax = plt.subplots(figsize=(11, 6))
    pivot.plot.bar(ax=ax, color=["#31784a", "#8ec49e", "#d9a441", "#5a8fb5"])
    ax.set_title("Reward by controlled initial-condition scenario")
    ax.set_ylabel("Episode reward")
    return _save(fig, "robustness_comparison.png")


def generate_multi_seed_plot(results: pd.DataFrame, path: Path | None = None) -> Path:
    if results.empty:
        raise ValueError("Cannot plot empty multi-seed results.")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.errorbar(
        results["training_seed"], results["evaluation_mean_reward"],
        yerr=results["evaluation_reward_std"], fmt="o", capsize=4, color="#31784a",
    )
    ax.set_title(f"{results['algorithm'].iloc[0]} evaluation across training seeds")
    ax.set_xlabel("Training seed")
    ax.set_ylabel("Mean evaluation reward ± episode SD")
    if path is None:
        algorithm = str(results["algorithm"].iloc[0]).lower()
        return _save(fig, f"{algorithm}_multi_seed_performance.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def generate_ddqn_exploration_schedule_plot(training_runs: dict[int, Path]) -> Path:
    if not training_runs:
        raise ValueError("At least one DDQN training run is required.")
    fig, ax = plt.subplots(figsize=(9, 5))
    for seed, profile_path in sorted(training_runs.items()):
        if not profile_path.is_file():
            raise FileNotFoundError(f"DDQN memory/exploration profile not found: {profile_path}")
        frame = pd.read_csv(profile_path)
        if not {"timestep", "exploration_rate"}.issubset(frame.columns):
            raise ValueError(f"DDQN training profile lacks epsilon data: {profile_path}")
        timestep_column = (
            "exploration_timestep"
            if "exploration_timestep" in frame.columns
            else "timestep"
        )
        schedule = frame[[timestep_column, "exploration_rate"]].dropna()
        if schedule.empty:
            raise ValueError(f"DDQN training profile contains no epsilon samples: {profile_path}")
        ax.plot(
            schedule[timestep_column],
            schedule["exploration_rate"],
            label=f"Training seed {seed}",
        )
    ax.set_title("DDQN exploration schedule recorded during training")
    ax.set_xlabel("Training environment steps")
    ax.set_ylabel("Observed epsilon (exploration rate)")
    ax.set_ylim(bottom=0)
    ax.legend()
    return _save(fig, "ddqn_exploration_schedule.png")
