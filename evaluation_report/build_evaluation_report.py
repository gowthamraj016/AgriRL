"""Build a three-algorithm evaluation report from saved AgriRL experiments."""

from __future__ import annotations

import json
import math
import sys
import textwrap
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
PHASE2 = ROOT / "phase2_enhanced"
SOURCE = PHASE2 / "outputs"
OUT = Path(__file__).resolve().parent
RESULTS = OUT / "results"
PLOTS = OUT / "plots"
REPORT = OUT / "report"
VIDEOS = OUT / "videos"
ALGORITHMS = ("PPO", "TRPO", "DDQN")
COLORS = {"PPO": "#2a7f62", "TRPO": "#d18b2c", "DDQN": "#4969a8"}
ACTION_NAMES = ("No treatment", "Low", "Medium", "High")
ACTION_COLORS = ("#8a9b86", "#79b5a5", "#e7bb67", "#c86c5a")
SCENARIO_ORDER = ("Normal", "Severe pest", "Low soil moisture", "High temperature")
SCENARIO_KEYS = {
    "Normal": "normal",
    "Severe pest": "high_pest",
    "Low soil moisture": "low_soil_moisture",
    "High temperature": "high_temperature",
}

for directory in (RESULTS, PLOTS, REPORT, VIDEOS):
    directory.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT))


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def scenario_states() -> dict[str, dict[str, float]]:
    from phase2_enhanced.evaluation.robustness_tests import SCENARIOS

    normal = {
        "pest_damage": 45.0,
        "crop_health": 65.0,
        "crop_stress": 35.0,
        "temperature": 25.0,
        "humidity": 60.0,
        "soil_moisture": 35.0,
        "ndvi": 0.62,
        "crop_growth_stage": 2.0,
        "pest_hotspots": 0.0,
    }
    hot = dict(normal, temperature=42.0)
    return {
        "normal": normal,
        "high_pest": dict(SCENARIOS["high_pest"]),
        "low_soil_moisture": dict(SCENARIOS["low_soil_moisture"]),
        "high_temperature": hot,
    }


def ensure_missing_scenario_traces() -> None:
    """Reuse existing high-pest/low-moisture traces; evaluate only missing cases."""
    from phase2_enhanced.evaluation.common_evaluator import evaluate_algorithm, load_agent

    states = scenario_states()
    existing = {
        "high_pest": SOURCE / "robustness" / "high_pest",
        "low_soil_moisture": SOURCE / "robustness" / "low_soil_moisture",
    }
    missing = ("normal", "high_temperature")
    for scenario in missing:
        for algorithm in ALGORITHMS:
            target = RESULTS / "raw" / "robustness" / scenario / algorithm.lower()
            trace = target / f"{algorithm.lower()}_evaluation_seed_915_transitions.csv"
            if trace.exists():
                continue
            evaluate_algorithm(
                algorithm,
                episodes=1,
                seed=915,
                initial_state=states[scenario],
                output_dir=target,
                preloaded_model=load_agent(algorithm),
                include_training_log=False,
            )


def scenario_trace_path(scenario: str, algorithm: str) -> Path:
    key = SCENARIO_KEYS[scenario]
    if key in ("high_pest", "low_soil_moisture"):
        return (
            SOURCE
            / "robustness"
            / key
            / algorithm.lower()
            / f"{algorithm.lower()}_evaluation_seed_915_transitions.csv"
        )
    return (
        RESULTS
        / "raw"
        / "robustness"
        / key
        / algorithm.lower()
        / f"{algorithm.lower()}_evaluation_seed_915_transitions.csv"
    )


def make_result_tables() -> tuple[pd.DataFrame, ...]:
    summaries = load_json(SOURCE / "evaluations" / "evaluation_summary.json")
    episodes = pd.read_csv(SOURCE / "evaluations" / "episode_results.csv")
    transitions = pd.read_csv(SOURCE / "evaluations" / "transition_results.csv")
    episodes = episodes[episodes["algorithm"].isin(ALGORITHMS)].copy()
    transitions = transitions[transitions["algorithm"].isin(ALGORITHMS)].copy()

    overall_rows = []
    safety_rows = []
    efficiency_rows = []
    episode_rows = []
    for algorithm in ALGORITHMS:
        summary = summaries[algorithm]
        alg_episodes = episodes[episodes["algorithm"] == algorithm].copy()
        alg_transitions = transitions[transitions["algorithm"] == algorithm].copy()
        alg_transitions["excessive_treatment"] = alg_transitions["excessive_penalty"] > 0
        safety_by_episode = alg_transitions.groupby("episode").agg(
            excessive_treatment_steps=("excessive_treatment", "sum"),
            high_treatment_steps=("action", lambda action: int((action == 3).sum())),
            hard_crop_collapse=("terminated", "max"),
            treatment_cost=("treatment_cost", "sum"),
        )
        alg_episodes = alg_episodes.merge(
            safety_by_episode, left_on="episode", right_index=True, how="left"
        )
        alg_episodes["excessive_treatment_episode"] = (
            alg_episodes["excessive_treatment_steps"].fillna(0) > 0
        ).astype(int)
        alg_episodes["high_treatment_rate_pct"] = (
            alg_episodes["high_treatment_steps"] / alg_episodes["episode_length"] * 100
        )
        alg_episodes["excessive_treatment_step_rate_pct"] = (
            alg_episodes["excessive_treatment_steps"] / alg_episodes["episode_length"] * 100
        )
        episode_rows.extend(alg_episodes.to_dict(orient="records"))

        overall_rows.append({
            "algorithm": algorithm,
            "episodes": int(summary["episodes"]),
            "mean_episode_reward": summary["mean_episode_reward"],
            "median_episode_reward": summary["median_episode_reward"],
            "reward_std": summary["std_episode_reward"],
            "reward_ci_95_low": summary["mean_episode_reward_ci_95_low"],
            "reward_ci_95_high": summary["mean_episode_reward_ci_95_high"],
            "cumulative_reward": summary["cumulative_reward"],
            "episode_completion_rate_pct": summary["episode_completion_rate_pct"],
            "agricultural_success_rate_pct": summary["agricultural_success_rate_pct"],
            "agricultural_failure_rate_pct": summary["agricultural_failure_rate_pct"],
            "mean_episode_length": summary["mean_episode_length"],
            "mean_initial_pest_damage_pct": summary["mean_initial_pest_damage"],
            "mean_final_pest_damage_pct": summary["mean_final_pest_damage"],
            "mean_pest_reduction_pct": summary["mean_pest_damage_reduction_pct"],
            "mean_initial_crop_health_pct": summary["mean_initial_crop_health"],
            "mean_final_crop_health_pct": summary["mean_final_crop_health"],
            "mean_crop_health_improvement_pct": summary["mean_crop_health_improvement_pct"],
        })

        n_steps = len(alg_transitions)
        safety_rows.append({
            "algorithm": algorithm,
            "episodes": len(alg_episodes),
            "crop_health_collapse_rate_pct": summary["crop_health_failure_count"] / len(alg_episodes) * 100,
            "episodes_with_excessive_treatment_pct": float(
                alg_episodes["excessive_treatment_episode"].mean() * 100
            ),
            "excessive_treatment_steps_pct": float(
                alg_transitions["excessive_treatment"].mean() * 100
            ),
            "high_treatment_steps_pct": float((alg_transitions["action"] == 3).mean() * 100),
            "high_treatment_steps": int((alg_transitions["action"] == 3).sum()),
            "treatment_cost_per_episode": summary["mean_total_treatment_cost"],
            "treatment_cost_total": float(alg_transitions["treatment_cost"].sum()),
            "hard_safety_constraint_violation_rate": "Not defined by environment",
            "steps": n_steps,
        })

        efficiency_rows.append({
            "algorithm": algorithm,
            "training_seed": summary["training"]["training_seed"],
            "inference_process_working_set_mean_mib": (
                summary.get("inference_working_set_mean_bytes") / (1024 ** 2)
                if summary.get("inference_working_set_mean_bytes") is not None
                else np.nan
            ),
            "training_environment_steps": summary["training_environment_steps"],
            "training_time_seconds": summary["training_duration_seconds"],
            "mean_inference_latency_ms": summary["mean_inference_latency_ms"],
            "median_inference_latency_ms": summary["median_inference_latency_ms"],
            "p95_inference_latency_ms": summary["p95_inference_latency_ms"],
            "model_size_bytes": summary["model_file_size_bytes"],
            "model_size_kib": summary["model_file_size_bytes"] / 1024,
            "training_peak_memory_bytes": summary.get("training_memory_peak_working_set_bytes"),
            "inference_peak_working_set_bytes": summary.get("inference_working_set_peak_bytes"),
            "sample_efficiency_at_80pct_success": "See independent-seed results",
        })

    overall = pd.DataFrame(overall_rows)
    safety = pd.DataFrame(safety_rows)
    efficiency = pd.DataFrame(efficiency_rows)
    episode_level = pd.DataFrame(episode_rows)

    seed_frames = []
    for algorithm in ALGORITHMS:
        path = SOURCE / "multi_seed" / f"{algorithm.lower()}_multi_seed.csv"
        seed_frames.append(pd.read_csv(path))
    seed_data = pd.concat(seed_frames, ignore_index=True)
    seed_data = seed_data[seed_data["algorithm"].isin(ALGORITHMS)]
    for row in efficiency_rows:
        seed_samples = seed_data.loc[
            seed_data["algorithm"] == row["algorithm"], "sample_efficiency_steps"
        ].dropna().astype(int).tolist()
        row["sample_efficiency_at_80pct_success"] = (
            ", ".join(f"{steps:,}" for steps in seed_samples) + " steps (training seeds 42/123/2026)"
            if seed_samples
            else "Not reached in 60,000 steps (3 seeds)"
        )
        efficiency.loc[
            efficiency["algorithm"] == row["algorithm"],
            "sample_efficiency_at_80pct_success",
        ] = row["sample_efficiency_at_80pct_success"]
    seed_summary = seed_data.groupby("algorithm").agg(
        training_seeds=("training_seed", "count"),
        mean_reward_across_training_seeds=("evaluation_mean_reward", "mean"),
        std_reward_across_training_seeds=("evaluation_mean_reward", "std"),
        mean_agricultural_success_rate_pct=("agricultural_success_rate_pct", "mean"),
        min_agricultural_success_rate_pct=("agricultural_success_rate_pct", "min"),
        max_agricultural_success_rate_pct=("agricultural_success_rate_pct", "max"),
        mean_training_time_seconds=("training_duration_seconds", "mean"),
        median_sample_efficiency_steps=("sample_efficiency_steps", "median"),
        min_sample_efficiency_steps=("sample_efficiency_steps", "min"),
        max_sample_efficiency_steps=("sample_efficiency_steps", "max"),
    ).reset_index()
    seed_data.to_csv(RESULTS / "training_seed_metrics.csv", index=False)
    seed_summary.to_csv(RESULTS / "training_seed_summary.csv", index=False)

    overall.to_csv(RESULTS / "overall_metrics.csv", index=False)
    episode_level.to_csv(RESULTS / "episode_level_metrics.csv", index=False)
    safety.to_csv(RESULTS / "safety_metrics.csv", index=False)
    efficiency.to_csv(RESULTS / "efficiency_metrics.csv", index=False)
    return overall, episode_level, safety, efficiency, seed_data, seed_summary


def make_robustness_table() -> pd.DataFrame:
    old = pd.read_csv(SOURCE / "robustness" / "robustness_results.csv")
    old = old[old["algorithm"].isin(ALGORITHMS)]
    rows = []
    for scenario in SCENARIO_ORDER:
        key = SCENARIO_KEYS[scenario]
        if key in ("high_pest", "low_soil_moisture"):
            part = old[old["scenario"] == key]
            for _, row in part.iterrows():
                rows.append({
                    "scenario": scenario,
                    "algorithm": row["algorithm"],
                    "seed": row["seed"],
                    "episodes": 1,
                    "episode_reward": row["episode_reward"],
                    "episode_completion_pct": float(not row["terminated"]) * 100,
                    "agricultural_success_pct": float(
                        not row["terminated"]
                        and row["final_pest_damage"] <= 20
                        and row["final_crop_health"] >= 50
                    ) * 100,
                    "initial_pest_damage_pct": row["initial_pest_damage"],
                    "final_pest_damage_pct": row["final_pest_damage"],
                    "initial_crop_health_pct": row["initial_crop_health"],
                    "final_crop_health_pct": row["final_crop_health"],
                    "treatment_cost": row["total_treatment_cost"],
                    "average_treatment_intensity": row["average_treatment_intensity"],
                    "source": "Existing controlled evaluation, seed 915, one episode",
                })
        else:
            for algorithm in ALGORITHMS:
                path = (
                    RESULTS / "raw" / "robustness" / key / algorithm.lower()
                    / f"{algorithm.lower()}_evaluation_seed_915_episodes.csv"
                )
                frame = pd.read_csv(path)
                row = frame.iloc[0]
                rows.append({
                    "scenario": scenario,
                    "algorithm": algorithm,
                    "seed": 915,
                    "episodes": 1,
                    "episode_reward": row["episode_reward"],
                    "episode_completion_pct": float(row["episode_completed"]) * 100,
                    "agricultural_success_pct": float(row["agricultural_success"]) * 100,
                    "initial_pest_damage_pct": row["initial_pest_damage"],
                    "final_pest_damage_pct": row["final_pest_damage"],
                    "initial_crop_health_pct": row["initial_crop_health"],
                    "final_crop_health_pct": row["final_crop_health"],
                    "treatment_cost": row["total_treatment_cost"],
                    "average_treatment_intensity": row["average_treatment_intensity"],
                    "source": "New controlled evaluation, seed 915, one episode",
                })

    result = pd.DataFrame(rows)
    result.to_csv(RESULTS / "robustness_metrics.csv", index=False)
    return result


def save_figures(
    overall: pd.DataFrame,
    episodes: pd.DataFrame,
    safety: pd.DataFrame,
    efficiency: pd.DataFrame,
    robustness: pd.DataFrame,
) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 12,
        "axes.labelsize": 9,
        "figure.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, ax = plt.subplots(figsize=(8, 4.8))
    x = np.arange(len(ALGORITHMS))
    width = 0.34
    for offset, column, label, color in (
        (-width / 2, "agricultural_success_rate_pct", "Agricultural success", "#2a7f62"),
        (width / 2, "episode_completion_rate_pct", "Episode completion", "#8ba6c8"),
    ):
        values = [overall.set_index("algorithm").loc[a, column] for a in ALGORITHMS]
        bars = ax.bar(x + offset, values, width, label=label, color=color)
        ax.bar_label(bars, fmt="%.0f%%", padding=3)
    ax.set_xticks(x, ALGORITHMS)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Rate (%)")
    ax.set_title("Completion is not the same as agricultural success")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(PLOTS / "success_rate.png", dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11, 4.2))
    safety_idx = safety.set_index("algorithm")
    charts = (
        ("crop_health_collapse_rate_pct", "Crop-health collapse", "% episodes"),
        ("episodes_with_excessive_treatment_pct", "Episodes with excess-treatment penalty", "% episodes"),
        ("high_treatment_steps_pct", "High-treatment action frequency", "% steps"),
    )
    for ax, (column, title, ylabel) in zip(axes, charts):
        values = [safety_idx.loc[a, column] for a in ALGORITHMS]
        bars = ax.bar(ALGORITHMS, values, color=[COLORS[a] for a in ALGORITHMS])
        ax.bar_label(bars, fmt="%.1f%%", padding=2, fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, max(10, max(values) * 1.25))
    fig.suptitle("Observed safety-related outcomes (hard constraints are not specified)", y=1.02)
    fig.tight_layout()
    fig.savefig(PLOTS / "safety_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    log_paths = {
        "PPO": ROOT / "results" / "training_log.csv",
        "TRPO": ROOT / "trpo_experiment" / "logs" / "training_log.csv",
        "DDQN": ROOT / "ddqn_experiment" / "logs" / "training_log.csv",
    }
    for algorithm, path in log_paths.items():
        if not path.exists():
            path = ROOT / f"{algorithm.lower()}_experiment" / "logs" / "training_log.csv"
        log = pd.read_csv(path)
        ax.plot(
            log["timestep"],
            log["reward_moving_avg"],
            label=algorithm,
            color=COLORS[algorithm],
            linewidth=1.6,
        )
    ax.set_xlabel("Environment timesteps")
    ax.set_ylabel("Episode reward (25-episode moving average)")
    ax.set_title("Recorded training learning curves")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(PLOTS / "learning_curves.png", dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11, 4.1))
    idx = efficiency.set_index("algorithm")
    for ax, column, title, ylabel, divisor in (
        (axes[0], "training_time_seconds", "Training time", "Seconds", 1),
        (axes[1], "mean_inference_latency_ms", "Mean / P95 inference", "Milliseconds", 1),
        (axes[2], "model_size_kib", "Checkpoint size", "KiB", 1),
    ):
        vals = [idx.loc[a, column] for a in ALGORITHMS]
        bars = ax.bar(ALGORITHMS, vals, color=[COLORS[a] for a in ALGORITHMS], alpha=0.85)
        if column == "mean_inference_latency_ms":
            p95 = [idx.loc[a, "p95_inference_latency_ms"] for a in ALGORITHMS]
            ax.scatter(ALGORITHMS, p95, marker="D", color="#222222", label="P95")
            ax.legend(frameon=False, fontsize=8)
        ax.bar_label(bars, fmt="%.3g", padding=2, fontsize=8)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
    fig.tight_layout()
    fig.savefig(PLOTS / "efficiency_comparison.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    data = [episodes.loc[episodes.algorithm == algorithm, "episode_reward"] for algorithm in ALGORITHMS]
    boxes = ax.boxplot(data, tick_labels=ALGORITHMS, patch_artist=True, showmeans=True)
    for patch, algorithm in zip(boxes["boxes"], ALGORITHMS):
        patch.set_facecolor(COLORS[algorithm])
        patch.set_alpha(0.65)
    ax.set_ylabel("Episode return")
    ax.set_title("Reward distribution across 10 evaluation episodes (seed range 515–524)")
    fig.tight_layout()
    fig.savefig(PLOTS / "reward_boxplot.png", dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, metric, ylabel, title in (
        (axes[0], "episode_reward", "Episode reward", "Reward by starting scenario"),
        (axes[1], "final_pest_damage_pct", "Final pest damage (%)", "Final pest damage by scenario"),
    ):
        pivot = robustness.pivot(index="scenario", columns="algorithm", values=metric).reindex(SCENARIO_ORDER)
        pivot.plot(kind="bar", ax=ax, color=[COLORS[a] for a in ALGORITHMS], width=0.78)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=20)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Controlled scenarios: one episode per algorithm and scenario", y=1.02)
    fig.tight_layout()
    fig.savefig(PLOTS / "robustness_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    transitions = pd.read_csv(SOURCE / "evaluations" / "transition_results.csv")
    transitions = transitions[transitions.algorithm.isin(ALGORITHMS)]
    distribution = transitions.groupby(["algorithm", "action"]).size().unstack(fill_value=0)
    distribution = distribution.reindex(index=ALGORITHMS, columns=range(4), fill_value=0)
    distribution_pct = distribution.div(distribution.sum(axis=1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bottom = np.zeros(len(ALGORITHMS))
    for action in range(4):
        vals = distribution_pct[action].to_numpy()
        bars = ax.bar(
            ALGORITHMS,
            vals,
            bottom=bottom,
            color=ACTION_COLORS[action],
            label=ACTION_NAMES[action],
        )
        for bar, value, base in zip(bars, vals, bottom):
            if value >= 6:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    base + value / 2,
                    f"{value:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=8,
                )
        bottom += vals
    ax.set_ylim(0, 100)
    ax.set_ylabel("Share of actions (%)")
    ax.set_title("Treatment decision distribution (250 steps per algorithm)")
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    fig.savefig(PLOTS / "treatment_distribution.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    overall_idx = overall.set_index("algorithm")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4))
    for ax, start, final, title in (
        (axes[0], "mean_initial_pest_damage_pct", "mean_final_pest_damage_pct", "Pest damage (%)"),
        (axes[1], "mean_initial_crop_health_pct", "mean_final_crop_health_pct", "Crop health (%)"),
    ):
        xloc = np.arange(len(ALGORITHMS))
        width = 0.35
        before = [overall_idx.loc[a, start] for a in ALGORITHMS]
        after = [overall_idx.loc[a, final] for a in ALGORITHMS]
        ax.bar(xloc - width / 2, before, width, label="Initial", color="#b9c3c0")
        ax.bar(xloc + width / 2, after, width, label="Final", color=[COLORS[a] for a in ALGORITHMS])
        ax.set_xticks(xloc, ALGORITHMS)
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.legend(frameon=False)
    fig.suptitle("Mean initial and final agricultural state")
    fig.tight_layout()
    fig.savefig(PLOTS / "crop_health_pest_comparison.png", dpi=300)
    plt.close(fig)


def generate_gif(scenario: str) -> Path:
    """Render a playback animation from actual saved environment transitions."""
    traces = {
        algorithm: pd.read_csv(scenario_trace_path(scenario, algorithm)).sort_values("step")
        for algorithm in ALGORITHMS
    }
    frame_count = min(len(trace) for trace in traces.values())
    width, height = 1150, 690
    frames: list[Image.Image] = []
    for current in range(1, frame_count + 1):
        image = Image.new("RGB", (width, height), "#f6f5ef")
        draw = ImageDraw.Draw(image)
        draw.text((28, 18), f"AgriRL policy comparison — {scenario}", fill="#1e3d31")
        draw.text(
            (28, 42),
            "Recorded AgGymEnv transitions; each row shows pest damage and crop health (0–100%).",
            fill="#444444",
        )
        for row_idx, algorithm in enumerate(ALGORITHMS):
            trace = traces[algorithm].iloc[:current]
            y0 = 85 + row_idx * 195
            chart = (285, y0 + 26, 890, y0 + 150)
            draw.text((28, y0), algorithm, fill=COLORS[algorithm])
            draw.rectangle(chart, outline="#a3a99f", width=1)
            for line_y in range(1, 4):
                y = chart[1] + (chart[3] - chart[1]) * line_y / 4
                draw.line((chart[0], y, chart[2], y), fill="#e1e2dc", width=1)
            for line_x in range(1, 5):
                x = chart[0] + (chart[2] - chart[0]) * line_x / 5
                draw.line((x, chart[1], x, chart[3]), fill="#e1e2dc", width=1)
            for col, color in (
                ("next_state_pest_damage", "#d27b32"),
                ("next_state_crop_health", "#2a7f62"),
            ):
                values = [float(trace.iloc[0][f"state_{'pest_damage' if 'pest' in col else 'crop_health'}"])]
                values.extend(float(v) for v in trace[col])
                points = []
                denom = max(1, frame_count)
                for step_idx, value in enumerate(values[: current + 1]):
                    x = chart[0] + (chart[2] - chart[0]) * step_idx / denom
                    y = chart[3] - (chart[3] - chart[1]) * min(100, max(0, value)) / 100
                    points.append((x, y))
                if len(points) > 1:
                    draw.line(points, fill=color, width=3)
            latest = trace.iloc[-1]
            cumulative = float(trace["reward"].sum())
            draw.text((28, y0 + 35), f"Step {int(latest.step)}/{frame_count}", fill="#333333")
            draw.text(
                (28, y0 + 57),
                f"Action: {latest.action_name}",
                fill="#333333",
            )
            draw.text(
                (28, y0 + 79),
                f"Reward: {latest.reward:+.2f} | Return: {cumulative:+.1f}",
                fill="#333333",
            )
            draw.text(
                (28, y0 + 101),
                f"Pest: {latest.next_state_pest_damage:.1f}% | Crop health: {latest.next_state_crop_health:.1f}%",
                fill="#333333",
            )
            draw.text((chart[0] + 8, chart[1] + 5), "Pest damage", fill="#d27b32")
            draw.text((chart[0] + 112, chart[1] + 5), "Crop health", fill="#2a7f62")
        draw.text(
            (28, height - 24),
            "Illustrative playback of recorded policy/environment data; not field imagery or a screen recording.",
            fill="#555555",
        )
        frames.append(image)
    path = VIDEOS / f"{SCENARIO_KEYS[scenario]}_comparison.gif"
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=360,
        loop=0,
        optimize=True,
    )
    return path


def make_markdown(
    overall: pd.DataFrame,
    safety: pd.DataFrame,
    efficiency: pd.DataFrame,
    robustness: pd.DataFrame,
    seed_summary: pd.DataFrame,
) -> str:
    def table(frame: pd.DataFrame, columns: list[str] | None = None) -> str:
        data = frame[columns] if columns else frame
        def display(value: Any) -> str:
            if pd.isna(value):
                return "N/A"
            if isinstance(value, (float, np.floating)):
                return f"{value:.2f}"
            return str(value)

        headers = [str(column) for column in data.columns]
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
        ]
        lines.extend(
            "| " + " | ".join(display(value) for value in row) + " |"
            for row in data.itertuples(index=False, name=None)
        )
        return "\n".join(lines)

    overall_view = overall[[
        "algorithm", "mean_episode_reward", "cumulative_reward",
        "agricultural_success_rate_pct", "agricultural_failure_rate_pct",
        "episode_completion_rate_pct", "mean_final_pest_damage_pct",
        "mean_pest_reduction_pct", "mean_final_crop_health_pct",
        "mean_crop_health_improvement_pct", "mean_episode_length",
    ]]
    safety_view = safety[[
        "algorithm", "crop_health_collapse_rate_pct",
        "episodes_with_excessive_treatment_pct", "excessive_treatment_steps_pct",
        "high_treatment_steps_pct", "treatment_cost_per_episode",
        "hard_safety_constraint_violation_rate",
    ]]
    efficiency_view = efficiency[[
        "algorithm", "training_time_seconds", "mean_inference_latency_ms",
        "p95_inference_latency_ms", "model_size_kib",
        "sample_efficiency_at_80pct_success", "training_peak_memory_bytes",
        "inference_peak_working_set_bytes",
    ]]

    lines = [
        "# AgriRL: Three-Algorithm Evaluation Report",
        "",
        "**Algorithms:** PPO, TRPO, DDQN  ",
        "**Environment:** AgGymEnv (9 observations, 4 discrete treatment actions)  ",
        "**Main evaluation:** 10 deterministic episodes per algorithm, seeds 515–524; 25-step limit  ",
        "**Scenario evaluation:** seed 915, one matched episode per algorithm in each controlled scenario",
        "",
        "## Executive summary",
        "",
        "All three policies completed all 10 main-test episodes without crop-health-collapse termination. "
        "Agricultural success is a separate, stricter measure requiring the episode to reach the horizon, "
        "final pest damage at or below 20%, and final crop health at or above 50%. On the main test, "
        "DDQN achieved 80% agricultural success, TRPO 10%, and PPO 0%. The result illustrates that "
        "positive return and successful episode completion do not guarantee the crop-outcome thresholds.",
        "",
        "No single algorithm is best in all categories: TRPO has the highest mean reward by a small margin; "
        "DDQN has the strongest main-test agricultural success and pest reduction, but also the highest "
        "treatment use and reward variability; PPO uses the least treatment, while TRPO has the smallest checkpoint.",
        "",
        "## Evaluation design and definitions",
        "",
        "- Same AgGymEnv, reward, deterministic policy inference, 25-step limit, evaluation seed sequence, "
        "and success thresholds were used for the main three-way comparison.",
        "- Episode completion = reaches the time limit without crop collapse (health <= 5).",
        "- Agricultural success = completed episode AND final pest <= 20% AND final crop health >= 50%.",
        "- Pest reduction = (initial pest - final pest) / initial pest * 100. Crop-health improvement "
        "= (final health - initial health) / initial health * 100.",
        "- The 95% intervals are two-sided Student's t intervals for the mean episode reward over 10 "
        "evaluation episodes; they are not confidence intervals over independently trained models.",
        "- Scenario comparisons use the existing one-episode controlled records for severe pest and low "
        "soil moisture. A matched normal baseline and high-temperature scenario were evaluated for this report. "
        "Scenario results are descriptive (n=1 per cell), not statistically conclusive.",
        "",
        "## Question 1 — Does the agent complete the agricultural task?",
        "",
        "### Metric: completion and agricultural success rates",
        "",
        table(overall_view),
        "",
        "![Completion and agricultural success](../plots/success_rate.png)",
        "",
        "All agents finished 10/10 episodes (100% completion), but the success threshold was met in 0/10 "
        "PPO, 1/10 TRPO, and 8/10 DDQN episodes. DDQN is best on this task outcome. The reward ranking "
        "does not match the agricultural-success ranking: TRPO's 67.91 mean reward slightly exceeds PPO "
        "(67.57), while DDQN's reward is lower (62.30) despite far more successful crop outcomes.",
        "",
        "DDQN reduced pest damage by 57.72% on average and achieved 80% success. PPO reduced pests by "
        "28.52% and did not meet both end-state thresholds; TRPO reduced pests by 35.14% with 10% success. "
        "Mean health improvement is reported relative to each episode's starting health; its denominator "
        "differs from final health level and should not be read as a percentage-point change.",
        "",
        "## Question 2 — Is the agent safe?",
        "",
        "AgGymEnv has crop-health-collapse termination (health <= 5) and explicit reward penalties for "
        "over-treatment and severe untreated pests. It does **not** define a separate formal safety "
        "constraint set. Accordingly, the evaluator's `constraint_violation_episode_rate_pct` is a "
        "crop-collapse proxy, not an independent constraint-violation measure. High treatment is not "
        "automatically counted as unsafe; it is separately measured, and an excessive-treatment event "
        "is identified only when the environment's actual `excessive_penalty` is positive.",
        "",
        table(safety_view),
        "",
        "![Safety comparison](../plots/safety_comparison.png)",
        "",
        "No collapse occurred in the main 30 episodes. In transitions, DDQN used high treatment in "
        f"{safety.loc[safety.algorithm == 'DDQN', 'high_treatment_steps_pct'].iloc[0]:.1f}% of steps and "
        f"received at least one excessive-treatment penalty in "
        f"{safety.loc[safety.algorithm == 'DDQN', 'episodes_with_excessive_treatment_pct'].iloc[0]:.0f}% "
        "of episodes; PPO and TRPO also triggered the environment's penalty conditions. This is a reward "
        "signal and treatment-pattern indicator, not proof of agronomic harm. No hard-constraint rate can "
        "be reported because no independent hard constraints are defined.",
        "",
        "## Question 3 — Is the agent computationally efficient?",
        "",
        table(efficiency_view),
        "",
        "![Computational efficiency](../plots/efficiency_comparison.png)",
        "",
        "The existing inference measurements use policy prediction timing (not environment stepping or "
        "rendering). DDQN has the lowest recorded mean and P95 inference latency; PPO has the shortest "
        "training time; TRPO has the smallest checkpoint. All models were trained for 60,000 environment steps. "
        "Training time depends on this machine and run conditions; it is not a hardware-independent ranking.",
        "",
        "For sample efficiency, the independent-seed checkpoint experiments recorded an 80% agricultural-"
        "success target. DDQN reached it at 15,000 steps for seed 42 and 25,000 for seeds 123 and 2026. "
        "PPO and TRPO did not reach the target within the 60,000-step budget. These checkpoint outcomes "
        "come from separate multi-seed experiments, not from the one primary checkpoint evaluation.",
        "",
        "## Question 4 — Is the agent consistent and stable?",
        "",
        "### Return distribution and independent training-seed evidence",
        "",
        table(overall[[
            "algorithm", "mean_episode_reward", "median_episode_reward", "reward_std",
            "reward_ci_95_low", "reward_ci_95_high",
        ]]),
        "",
        "![Episode reward distribution](../plots/reward_boxplot.png)",
        "",
        table(seed_summary[[
            "algorithm", "training_seeds", "mean_reward_across_training_seeds",
            "std_reward_across_training_seeds", "mean_agricultural_success_rate_pct",
            "min_agricultural_success_rate_pct", "max_agricultural_success_rate_pct",
        ]]),
        "",
        "DDQN shows the widest primary evaluation reward spread (standard deviation 21.12), while PPO "
        "has the narrowest (15.26). However, across three independently trained seeds, success varies "
        "substantially for every algorithm. This indicates meaningful seed sensitivity and limits claims "
        "based on one trained model.",
        "",
        "![Training learning curves](../plots/learning_curves.png)",
        "",
        "Training curves are the existing 25-episode moving averages; no uncertainty band is shown because "
        "the single-run Phase 1 logs do not provide aligned per-timestep replicate distributions.",
        "",
        "## Question 5 — Can the agent adapt to different agricultural conditions?",
        "",
        "![Scenario comparison](../plots/robustness_comparison.png)",
        "",
        table(robustness[[
            "scenario", "algorithm", "episode_reward", "agricultural_success_pct",
            "initial_pest_damage_pct", "final_pest_damage_pct", "final_crop_health_pct",
            "treatment_cost",
        ]]),
        "",
        "The scenarios use valid AgGymEnv initial-state overrides; no dynamics or reward parameters were "
        "changed. Severe pest, low soil moisture, fixed normal baseline, and high temperature are included. "
        "Each cell is one seeded episode, so trajectory randomness can affect rankings. High-temperature "
        "stress is represented by a 42°C initial temperature; the environment does not provide a separate "
        "heat-wave dynamics switch. The small scenario sample supports demonstrations, not robust statistical "
        "claims.",
        "",
        "Treatment choices differ: the primary evaluation action mix is shown below.",
        "",
        "![Treatment distribution](../plots/treatment_distribution.png)",
        "",
        "![Pest and crop-health outcomes](../plots/crop_health_pest_comparison.png)",
        "",
        "## Algorithm-by-category conclusion",
        "",
        "| Category | Best observed | Evidence and caveat |",
        "|---|---|---|",
        "| Agricultural effectiveness / success | DDQN | 80% main-test agricultural success and 57.72% mean pest reduction; n=10 episodes. |",
        "| Safety | No unique winner | 0% collapse for all; hard constraint violations are not defined. Compare exact penalty and treatment frequencies, not a fabricated safety score. |",
        "| Computational efficiency | DDQN for inference; PPO for training time; TRPO for checkpoint size | DDQN lowest latency; PPO trained fastest; TRPO's checkpoint is smallest. Hardware-dependent. |",
        "| Stability / consistency | PPO on primary reward spread | Lowest reward SD among main evaluation; cross-seed variability remains material for all three. |",
        "| Environmental robustness | No defensible universal winner | Controlled scenario evidence is only one episode per algorithm-condition. Use as demonstration, not ranking. |",
        "",
        "## Demonstration sessions",
        "",
        "The `videos/` folder contains four animated GIF playback demonstrations (normal, severe pest, low "
        "soil moisture, and high temperature). They are generated from saved policy/environment transition "
        "records and show per-step action, reward, cumulative reward, pest damage, crop health, and step. "
        "They are not field imagery or screen recordings.",
        "",
        "## Limitations and remaining work",
        "",
        "- Main effectiveness/reward estimates use 10 episodes per trained checkpoint. Increase evaluation "
        "episodes and training seeds before strong generalization claims.",
        "- Robustness cells use n=1 per algorithm/scenario; repeat over a predeclared seed set.",
        "- Formal constraint-violation rate is unavailable: the environment has no independent constraints "
        "beyond crop-collapse termination and reward penalties.",
        "- Training-memory values were not consistently measured for the primary runs; efficiency CSV "
        "records unavailable values as blank. Inference process working-set figures are recorded but include "
        "runtime overhead and should not be treated as model-only memory.",
        "- Videos are generated playback animations, not live recordings. For a live desktop capture, run "
        "`python -m phase2_enhanced.demo.app` and record the screen separately.",
        "- Results describe a simulated environment and do not establish real-world agricultural effectiveness.",
        "",
        "## Reproducibility and source data",
        "",
        "This report reuses Phase 2 evaluation artifacts under `phase2_enhanced/outputs/`. Only missing "
        "normal and high-temperature scenario episodes were evaluated for this report. Models, training "
        "configurations, the environment, and reward function were not modified. CSV files in `results/` "
        "are the consolidated machine-readable report tables.",
        "",
    ]
    return "\n".join(lines)


def add_pdf_text_page(
    pdf: PdfPages,
    title: str,
    paragraphs: list[str],
    table_data: pd.DataFrame | None = None,
    plot: Path | None = None,
) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.08, 0.95, title, fontsize=17, weight="bold", color="#203e32", va="top")
    y = 0.90
    for paragraph in paragraphs:
        wrapped = textwrap.fill(paragraph, width=118)
        fig.text(
            0.08, y, wrapped, fontsize=8.4, color="#252525",
            va="top", linespacing=1.2,
        )
        y -= (wrapped.count("\n") + 1) * 0.0145 + 0.012
    if table_data is not None:
        ax = fig.add_axes([0.07, 0.36, 0.86, 0.19])
        ax.axis("off")
        display = table_data.copy()
        for column in display:
            if pd.api.types.is_numeric_dtype(display[column]):
                display[column] = display[column].map(
                    lambda value: "" if pd.isna(value) else f"{value:.2f}"
                )
        table = ax.table(
            cellText=display.values,
            colLabels=display.columns,
            loc="center",
            cellLoc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7)
        table.scale(1, 1.45)
    if plot is not None and plot.exists():
        image = plt.imread(plot)
        ax = fig.add_axes([0.09, 0.04, 0.82, 0.29])
        ax.imshow(image)
        ax.axis("off")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def write_pdf(
    overall: pd.DataFrame,
    safety: pd.DataFrame,
    efficiency: pd.DataFrame,
    robustness: pd.DataFrame,
    seed_summary: pd.DataFrame,
) -> None:
    path = REPORT / "evaluation_report.pdf"
    with PdfPages(path) as pdf:
        add_pdf_text_page(
            pdf,
            "AgriRL Evaluation Report",
            [
                "Comparative evaluation of PPO, TRPO, and DDQN on the same simulated agricultural pest-management task.",
                "AgGymEnv | 10 main evaluation episodes per model | seeds 515–524 | horizon 25 steps | deterministic actions",
                "Headline result: episode completion was 100% for every model, but agricultural success was PPO 0%, TRPO 10%, and DDQN 80%.",
                "The difference matters: surviving the episode does not guarantee both pest control and crop-health thresholds are satisfied.",
                "Evidence is from the project's saved evaluation artifacts, plus matched normal and high-temperature scenario rollouts generated for this report. See the accompanying Markdown for metric definitions and detailed caveats.",
            ],
            overall[[
                "algorithm", "mean_episode_reward", "agricultural_success_rate_pct",
                "episode_completion_rate_pct", "mean_pest_reduction_pct",
            ]],
            PLOTS / "success_rate.png",
        )
        add_pdf_text_page(
            pdf,
            "1. Task Effectiveness",
            [
                "Question: Does the agent complete the task? Completion means the policy reaches the 25-step time limit without crop-health collapse. Agricultural success is stricter: completion plus final pest damage <=20% and crop health >=50%.",
                "DDQN best met the agricultural thresholds in this evaluation (8 of 10 episodes). PPO and TRPO also completed every episode, but completion alone should not be presented as task success.",
                "Reward is not a substitute for agricultural outcomes: TRPO had the highest average return, while DDQN had the highest agricultural success.",
            ],
            overall[[
                "algorithm", "mean_episode_reward", "cumulative_reward",
                "agricultural_success_rate_pct", "episode_completion_rate_pct",
                "mean_pest_reduction_pct", "mean_crop_health_improvement_pct",
            ]],
            PLOTS / "crop_health_pest_comparison.png",
        )
        add_pdf_text_page(
            pdf,
            "2. Safety and Treatment Restraint",
            [
                "Question: Is the agent safe? The environment explicitly terminates at crop health <=5 and applies a reward penalty for excessive treatment under defined pest-pressure conditions.",
                "No crop collapse was observed in the 30 primary episodes. The environment does not define a separate set of hard safety constraints; therefore an independent constraint-violation rate is unavailable. The project's existing constraint-rate field is a crop-collapse proxy.",
                "A high-treatment action is not automatically unsafe. This report separately measures high-action frequency and actual transitions with positive excessive-treatment penalties.",
            ],
            safety[[
                "algorithm", "crop_health_collapse_rate_pct",
                "episodes_with_excessive_treatment_pct",
                "excessive_treatment_steps_pct", "high_treatment_steps_pct",
                "treatment_cost_per_episode",
            ]],
            PLOTS / "safety_comparison.png",
        )
        add_pdf_text_page(
            pdf,
            "3. Computational Efficiency",
            [
                "All primary models used 60,000 training environment steps. Reported training durations and checkpoint sizes come from recorded run metadata. Prediction latency uses warm-up and timed policy-only calls in the existing evaluator; it excludes environment transitions and rendering.",
                "DDQN has the lowest measured inference latency; PPO has the shortest recorded training duration, and TRPO has the smallest checkpoint. These are different efficiency dimensions, and timings depend on this machine.",
                "Independent-seed sample-efficiency checkpoints show DDQN reaching the 80% agricultural-success target at 15k, 25k, and 25k steps. PPO and TRPO did not reach that target within 60k steps.",
            ],
            efficiency[[
                "algorithm", "training_time_seconds", "mean_inference_latency_ms",
                "p95_inference_latency_ms", "model_size_kib",
            ]],
            PLOTS / "efficiency_comparison.png",
        )
        add_pdf_text_page(
            pdf,
            "4. Stability and Consistency",
            [
                "The main return distribution has 10 evaluation episodes per algorithm. The reported confidence interval is a Student's t interval for the mean return; it does not represent uncertainty across model-training runs.",
                "PPO has the lowest standard deviation in the primary evaluation. Three independent training seeds provide a second, more informative view of seed sensitivity; agricultural success varies across seeds for each algorithm.",
                "Learning curves show the existing recorded 25-episode moving averages. No uncertainty band is fabricated where aligned repeated runs are unavailable.",
            ],
            seed_summary[[
                "algorithm", "training_seeds", "mean_reward_across_training_seeds",
                "std_reward_across_training_seeds", "mean_agricultural_success_rate_pct",
            ]],
            PLOTS / "reward_boxplot.png",
        )
        add_pdf_text_page(
            pdf,
            "5. Environmental Robustness",
            [
                "Scenarios vary only valid initial state fields; environment dynamics and reward logic remain unchanged. Normal baseline, severe pest, low soil moisture, and high temperature are compared under the same seed across PPO, TRPO, and DDQN.",
                "Each scenario has one episode per algorithm. Results demonstrate how the policies respond but are too small to support robust statistical ranking. Repeat each condition over multiple seeds before concluding which policy is most robust.",
                "The animations in the videos folder replay saved state/action/reward transitions for all three algorithms.",
            ],
            robustness[[
                "scenario", "algorithm", "episode_reward", "final_pest_damage_pct",
                "final_crop_health_pct", "treatment_cost",
            ]],
            PLOTS / "robustness_comparison.png",
        )
        add_pdf_text_page(
            pdf,
            "Conclusions and Limitations",
            [
                "Category winners differ. DDQN leads observed agricultural success and pest reduction; TRPO has the highest mean primary reward; DDQN has the fastest inference; PPO has the smallest reward spread in the 10-episode primary evaluation and the shortest measured training time.",
                "No unique safety winner is justified because no standalone hard-constraint framework exists. All policies avoided crop collapse in the tested episodes; treatment penalties and treatment rates are disclosed separately.",
                "Robustness evidence is n=1 per scenario, and primary checkpoint evaluation is n=10. Expand both evaluation episodes and independent training seeds for stronger claims.",
                "The accompanying animated GIFs are playback from real simulator traces, not live-screen recordings or field videos. All results are simulated and are not evidence of field effectiveness.",
            ],
            overall[[
                "algorithm", "mean_episode_reward", "reward_std",
                "agricultural_success_rate_pct", "episode_completion_rate_pct",
            ]],
            PLOTS / "treatment_distribution.png",
        )


def main() -> None:
    ensure_missing_scenario_traces()
    overall, episodes, safety, efficiency, _, seed_summary = make_result_tables()
    robustness = make_robustness_table()
    save_figures(overall, episodes, safety, efficiency, robustness)
    for scenario in SCENARIO_ORDER:
        generate_gif(scenario)
    markdown = make_markdown(overall, safety, efficiency, robustness, seed_summary)
    (REPORT / "evaluation_report.md").write_text(markdown, encoding="utf-8")
    write_pdf(overall, safety, efficiency, robustness, seed_summary)
    (VIDEOS / "README.md").write_text(
        "# Experimental playback demonstrations\n\n"
        "The GIFs in this folder are animations rendered from the saved AgGymEnv transition records. "
        "Each compares PPO, TRPO, and DDQN in the same initial-condition scenario and displays the "
        "step, action, immediate reward, cumulative reward, pest damage, and crop health. They are "
        "simulator playback visualizations, not field imagery or desktop screen captures.\n",
        encoding="utf-8",
    )
    print(f"Report: {REPORT / 'evaluation_report.pdf'}")
    print(f"Markdown: {REPORT / 'evaluation_report.md'}")
    print(f"Results: {RESULTS}")
    print(f"Plots: {PLOTS}")
    print(f"Videos: {VIDEOS}")


if __name__ == "__main__":
    main()
