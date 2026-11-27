"""Evaluate A2C and PPO on the same held-out episode seeds and create plots."""

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from stable_baselines3 import A2C, PPO

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from agrirl_env import AgGymEnv

A2C_MODEL = EXPERIMENT_DIR / "models" / "agrirl_a2c.zip"
PPO_MODEL = ROOT / "models" / "agrirl_ppo_improved.zip"
RESULTS_DIR = EXPERIMENT_DIR / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
ACTION_COLORS = ["#4caf50", "#29b6f6", "#ffa726", "#ef5350"]
ACTION_NAMES = [AgGymEnv.ACTION_NAMES[index] for index in range(4)]


def evaluate_one(model, algorithm: str, episodes: int, seed_start: int):
    env = AgGymEnv(
        dataset_path=str(ROOT / "agriculture_dataset.csv"),
        mode="eval",
        seed=seed_start,
    )
    step_records = []
    episode_records = []

    for episode in range(1, episodes + 1):
        observation, info = env.reset(seed=seed_start + episode)
        initial_pest = info["pest_damage"]
        initial_health = info["crop_health"]
        episode_reward = 0.0
        actions = []
        done = False
        timestep = 0

        while not done:
            timestep += 1
            action, _ = model.predict(observation, deterministic=True)
            action = int(action)
            actions.append(action)

            state = env.state.copy()
            observation, reward, terminated, truncated, step_info = env.step(action)
            done = terminated or truncated
            episode_reward += float(reward)

            step_records.append({
                "algorithm": algorithm,
                "episode": episode,
                "timestep": timestep,
                "pest_damage": round(state["pest_damage"], 2),
                "crop_health": round(state["crop_health"], 2),
                "temperature": round(state["temperature"], 2),
                "humidity": round(state["humidity"], 2),
                "soil_moisture": round(state["soil_moisture"], 2),
                "ndvi": round(state["ndvi"], 3),
                "crop_growth_stage": int(state["crop_growth_stage"]),
                "pest_hotspots": int(state["pest_hotspots"]),
                "selected_action": action,
                "treatment_name": step_info["action_name"],
                "reward": round(float(reward), 4),
                "next_pest_damage": round(float(step_info["pest_damage_next"]), 2),
                "next_crop_health": round(float(step_info["crop_health_next"]), 2),
            })

        episode_steps = step_records[-timestep:]
        episode_records.append({
            "algorithm": algorithm,
            "episode": episode,
            "reward": episode_reward,
            "length": timestep,
            "init_pest": initial_pest,
            "final_pest": episode_steps[-1]["next_pest_damage"],
            "init_health": initial_health,
            "final_health": episode_steps[-1]["next_crop_health"],
            "treatment_changes": sum(a != b for a, b in zip(actions, actions[1:])),
        })

    env.close()
    return pd.DataFrame(step_records), pd.DataFrame(episode_records)


def summarize(steps: pd.DataFrame, episodes: pd.DataFrame):
    episode_rewards = episodes["reward"]
    pest_before = float(episodes["init_pest"].mean())
    pest_after = float(episodes["final_pest"].mean())
    health_before = float(episodes["init_health"].mean())
    health_after = float(episodes["final_health"].mean())
    action_counts = steps["selected_action"].value_counts()
    total_steps = len(steps)
    return {
        "episodes": int(episodes["episode"].nunique()),
        "mean_episode_reward": round(float(episode_rewards.mean()), 2),
        "std_episode_reward": round(float(episode_rewards.std()), 2),
        "cumulative_reward": round(float(episode_rewards.sum()), 2),
        "mean_pest_before": round(pest_before, 2),
        "mean_pest_after": round(pest_after, 2),
        "pest_reduction_pct": round((pest_before - pest_after) / pest_before * 100, 2) if pest_before else 0.0,
        "mean_health_before": round(health_before, 2),
        "mean_health_after": round(health_after, 2),
        "health_improvement_pct": round((health_after - health_before) / health_before * 100, 2) if health_before else 0.0,
        "average_treatment_intensity": round(float(steps["selected_action"].mean()), 2),
        "treatment_distribution_pct": {
            AgGymEnv.ACTION_NAMES[index]: round(float(action_counts.get(index, 0)) / total_steps * 100, 2)
            for index in range(4)
        },
        "treatment_changes_per_episode": round(float(episodes["treatment_changes"].mean()), 2),
        "mean_episode_length": round(float(episodes["length"].mean()), 2),
    }


def save_comparison_plots(steps: pd.DataFrame, episodes: pd.DataFrame):
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    algorithms = ["A2C", "PPO"]
    training_logs = {
        "A2C": EXPERIMENT_DIR / "logs" / "training_log.csv",
        "PPO": ROOT / "logs" / "training_log.csv",
    }

    fig, ax = plt.subplots(figsize=(8, 5))
    plotted = False
    for algorithm, path in training_logs.items():
        if path.exists():
            training = pd.read_csv(path)
            reward_column = "reward_moving_avg" if "reward_moving_avg" in training else "reward"
            ax.plot(training["timestep"], training[reward_column], label=f"{algorithm} 25-episode moving average")
            plotted = True
    ax.set_title("A. Training Reward Convergence")
    ax.set_xlabel("Training timesteps")
    ax.set_ylabel("Episode reward")
    if plotted:
        ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "plot_a_training_reward_convergence.png", dpi=180)
    plt.close(fig)

    metrics = {algorithm: summarize(steps[steps.algorithm == algorithm], episodes[episodes.algorithm == algorithm]) for algorithm in algorithms}

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(4)
    width = 0.36
    for position, algorithm in enumerate(algorithms):
        values = [metrics[algorithm]["treatment_distribution_pct"][name] for name in ACTION_NAMES]
        ax.bar(x + (position - 0.5) * width, values, width, label=algorithm, color=["#2583a6", "#cf6845"][position])
    ax.set_xticks(x, ACTION_NAMES, rotation=12)
    ax.set_ylabel("Recommendation frequency (%)")
    ax.set_title("B. Treatment Recommendation Distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "plot_b_treatment_recommendation_distribution.png", dpi=180)
    plt.close(fig)

    for metric, before, after, title, filename, ylabel in [
        ("pest", "init_pest", "final_pest", "C. Pest Damage Before and After", "plot_c_pest_damage_before_vs_after.png", "Pest damage (%)"),
        ("health", "init_health", "final_health", "D. Crop Health Before and After", "plot_d_crop_health_before_vs_after.png", "Crop health (%)"),
    ]:
        fig, ax = plt.subplots(figsize=(9, 5))
        data = []
        labels = []
        colors = []
        for algorithm in algorithms:
            subset = episodes[episodes.algorithm == algorithm]
            data.extend([subset[before], subset[after]])
            labels.extend([f"{algorithm}\nBefore", f"{algorithm}\nAfter"])
            colors.extend(["#dcecf0" if metric == "pest" else "#f4e5d5", "#b7d6c8"])
        boxes = ax.boxplot(data, tick_labels=labels, patch_artist=True, widths=0.55)
        for box, color in zip(boxes["boxes"], colors):
            box.set_facecolor(color)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(PLOTS_DIR / filename, dpi=180)
        plt.close(fig)

    steps = steps.copy()
    bins = [0, 20, 40, 60, 80, 100.0001]
    labels = ["0-20", "20-40", "40-60", "60-80", "80-100"]
    steps["pest_bin"] = pd.cut(steps["pest_damage"], bins=bins, labels=labels, right=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    for algorithm, color in zip(algorithms, ["#2583a6", "#cf6845"]):
        subset = steps[steps.algorithm == algorithm]
        intensity = subset.groupby("pest_bin", observed=False)["selected_action"].mean().reindex(labels)
        ax.plot(labels, intensity, marker="o", linewidth=2, label=algorithm, color=color)
    ax.set_ylim(-0.1, 3.1)
    ax.set_xlabel("Pest severity (%)")
    ax.set_ylabel("Mean treatment intensity [0-3]")
    ax.set_title("E. Treatment Intensity by Pest Severity")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "plot_e_treatment_intensity_vs_pest_severity.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, algorithm in zip(axes, algorithms):
        subset = steps[steps.algorithm == algorithm]
        table = pd.crosstab(subset["pest_bin"], subset["selected_action"], normalize="index")
        table = table.reindex(index=labels, columns=range(4), fill_value=0).fillna(0) * 100
        table.plot(kind="bar", stacked=True, color=ACTION_COLORS, ax=ax, legend=False, width=0.72)
        ax.set_title(algorithm)
        ax.set_xlabel("Pest severity (%)")
        ax.tick_params(axis="x", rotation=20)
    axes[0].set_ylabel("Action share (%)")
    axes[1].legend(ACTION_NAMES, title="Treatment", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.suptitle("F. Recommended Treatment by Pest Severity")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "plot_f_pest_severity_vs_recommended_treatment.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    for algorithm, color in zip(algorithms, ["#2583a6", "#cf6845"]):
        subset = episodes.loc[episodes.algorithm == algorithm, "reward"]
        sns.histplot(subset, bins=18, stat="density", element="step", fill=False, color=color, label=algorithm, ax=ax)
    ax.set_xlabel("Episode reward")
    ax.set_title("G. Evaluation Episode Reward Distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "plot_g_reward_distribution.png", dpi=180)
    plt.close(fig)

    comparison_metrics = [
        ("mean_episode_reward", "Mean episode reward"),
        ("pest_reduction_pct", "Pest reduction (%)"),
        ("health_improvement_pct", "Health improvement (%)"),
        ("average_treatment_intensity", "Treatment intensity [0-3]"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, (key, title) in zip(axes.flat, comparison_metrics):
        values = [metrics[algorithm][key] for algorithm in algorithms]
        bars = ax.bar(algorithms, values, color=["#2583a6", "#cf6845"], width=0.55)
        ax.set_title(title)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value:.2f}", ha="center", va="bottom")
    fig.suptitle("A2C vs PPO on Matched Held-Out Episodes")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "algorithm_comparison_dashboard.png", dpi=180)
    plt.close(fig)


def save_algorithm_plots(steps: pd.DataFrame, episodes: pd.DataFrame, algorithm: str):
    """Save the standard A-G evaluation plots for one algorithm only."""
    algorithm_dir = PLOTS_DIR / algorithm.lower()
    algorithm_dir.mkdir(parents=True, exist_ok=True)
    training_log = EXPERIMENT_DIR / "logs" / "training_log.csv"
    color = "#2583a6" if algorithm == "A2C" else "#648b50"

    fig, ax = plt.subplots(figsize=(8, 5))
    if training_log.exists():
        training = pd.read_csv(training_log)
        reward_column = "reward_moving_avg" if "reward_moving_avg" in training else "reward"
        ax.plot(training["timestep"], training[reward_column], color=color, linewidth=2)
        ax.set_xlabel("Training timesteps")
        ax.set_ylabel("Episode reward")
    else:
        ax.plot(episodes["episode"], episodes["reward"], color=color, linewidth=2)
        ax.set_xlabel("Episode")
        ax.set_ylabel("Episode reward")
    ax.set_title(f"A. {algorithm} Training Reward Convergence")
    fig.tight_layout()
    fig.savefig(algorithm_dir / "plot_a_training_reward_convergence.png", dpi=180)
    plt.close(fig)

    action_counts = steps["selected_action"].value_counts()
    percentages = [float(action_counts.get(index, 0)) / len(steps) * 100 for index in range(4)]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(ACTION_NAMES, percentages, color=ACTION_COLORS, edgecolor="#222222")
    ax.set_ylabel("Recommendation frequency (%)")
    ax.set_title(f"B. {algorithm} Treatment Recommendation Distribution")
    for bar, value in zip(bars, percentages):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 1, f"{value:.1f}%", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(algorithm_dir / "plot_b_treatment_recommendation_distribution.png", dpi=180)
    plt.close(fig)

    for before, after, title, filename, ylabel in [
        ("init_pest", "final_pest", "C. Pest Damage Before and After", "plot_c_pest_damage_before_vs_after.png", "Pest damage (%)"),
        ("init_health", "final_health", "D. Crop Health Before and After", "plot_d_crop_health_before_vs_after.png", "Crop health (%)"),
    ]:
        fig, ax = plt.subplots(figsize=(8, 5))
        boxplot = ax.boxplot([episodes[before], episodes[after]], tick_labels=["Before", "After"], patch_artist=True)
        boxplot["boxes"][0].set_facecolor("#dcecf0")
        boxplot["boxes"][1].set_facecolor("#b7d6c8")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{title} ({algorithm})")
        fig.tight_layout()
        fig.savefig(algorithm_dir / filename, dpi=180)
        plt.close(fig)

    plot_steps = steps.copy()
    bins = [0, 20, 40, 60, 80, 100.0001]
    severity_labels = ["0-20", "20-40", "40-60", "60-80", "80-100"]
    plot_steps["pest_bin"] = pd.cut(plot_steps["pest_damage"], bins=bins, labels=severity_labels, right=False)
    intensity = plot_steps.groupby("pest_bin", observed=False)["selected_action"].mean().reindex(severity_labels)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(severity_labels, intensity, marker="o", color=color, linewidth=2)
    ax.set_ylim(-0.1, 3.1)
    ax.set_xlabel("Pest severity (%)")
    ax.set_ylabel("Mean treatment intensity [0-3]")
    ax.set_title(f"E. {algorithm} Treatment Intensity by Pest Severity")
    fig.tight_layout()
    fig.savefig(algorithm_dir / "plot_e_treatment_intensity_vs_pest_severity.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    treatment_table = pd.crosstab(plot_steps["pest_bin"], plot_steps["selected_action"], normalize="index")
    treatment_table = treatment_table.reindex(index=severity_labels, columns=range(4), fill_value=0).fillna(0) * 100
    treatment_table.plot(kind="bar", stacked=True, color=ACTION_COLORS, ax=ax, width=0.72)
    ax.set_xlabel("Pest severity (%)")
    ax.set_ylabel("Action share (%)")
    ax.set_title(f"F. {algorithm} Recommended Treatment by Pest Severity")
    ax.legend(ACTION_NAMES, title="Treatment", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(algorithm_dir / "plot_f_pest_severity_vs_recommended_treatment.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(episodes["reward"], bins=18, stat="density", element="step", fill=False, color=color, ax=ax)
    ax.set_xlabel("Episode reward")
    ax.set_ylabel("Density")
    ax.set_title(f"G. {algorithm} Evaluation Episode Reward Distribution")
    fig.tight_layout()
    fig.savefig(algorithm_dir / "plot_g_reward_distribution.png", dpi=180)
    plt.close(fig)


def evaluate_and_compare(episodes: int = 60, seed_start: int = 10000):
    if not A2C_MODEL.exists():
        raise FileNotFoundError(f"Train A2C first; model not found: {A2C_MODEL}")
    if not PPO_MODEL.exists():
        raise FileNotFoundError(f"Existing PPO baseline not found: {PPO_MODEL}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    models = [
        ("A2C", A2C.load(str(A2C_MODEL), device="cpu")),
        ("PPO", PPO.load(str(PPO_MODEL), device="cpu")),
    ]
    all_steps = []
    all_episodes = []
    summaries = {}

    for algorithm, model in models:
        print(f"Evaluating {algorithm} on {episodes} held-out episodes...")
        step_frame, episode_frame = evaluate_one(model, algorithm, episodes, seed_start)
        all_steps.append(step_frame)
        all_episodes.append(episode_frame)
        summaries[algorithm] = summarize(step_frame, episode_frame)

    steps = pd.concat(all_steps, ignore_index=True)
    episode_results = pd.concat(all_episodes, ignore_index=True)
    steps.to_csv(RESULTS_DIR / "evaluation_results.csv", index=False)
    episode_results.to_csv(RESULTS_DIR / "evaluation_episodes.csv", index=False)
    (RESULTS_DIR / "evaluation_metrics.json").write_text(json.dumps(summaries, indent=4), encoding="utf-8")

    comparison_rows = []
    for algorithm, summary in summaries.items():
        comparison_rows.append({"algorithm": algorithm, **{key: value for key, value in summary.items() if key != "treatment_distribution_pct"}})
        for treatment, percentage in summary["treatment_distribution_pct"].items():
            comparison_rows[-1][f"treatment_pct_{treatment.lower().replace(' ', '_')}"] = percentage
    pd.DataFrame(comparison_rows).to_csv(RESULTS_DIR / "comparison_summary.csv", index=False)
    save_comparison_plots(steps, episode_results)
    for algorithm in ("A2C", "PPO"):
        save_algorithm_plots(steps[steps.algorithm == algorithm], episode_results[episode_results.algorithm == algorithm], algorithm)

    print(f"Comparison metrics saved to {RESULTS_DIR / 'comparison_summary.csv'}")
    print(f"Evaluation plots saved to {PLOTS_DIR}")
    return summaries


if __name__ == "__main__":
    evaluate_and_compare()