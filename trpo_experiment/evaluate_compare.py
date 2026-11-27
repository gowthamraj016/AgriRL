"""Compare PPO, TRPO, and DDQN on matched held-out episodes."""

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sb3_contrib import TRPO
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from agrirl_env import AgGymEnv
from ddqn_experiment.train_ddqn import DoubleDQN

TRPO_MODEL = EXPERIMENT_DIR / "models" / "agrirl_trpo.zip"
PPO_MODEL = ROOT / "models" / "agrirl_ppo_improved.zip"
DDQN_MODEL = ROOT / "ddqn_experiment" / "models" / "agrirl_ddqn.zip"
RESULTS_DIR = ROOT / "all_comparison"
PLOTS_DIR = RESULTS_DIR / "plots"
DDQN_RESULTS_DIR = ROOT / "ddqn_experiment" / "results"
ACTION_NAMES = [AgGymEnv.ACTION_NAMES[index] for index in range(4)]
ALGORITHM_COLORS = {"TRPO": "#2583a6", "PPO": "#648b50", "DDQN": "#c49a32"}
ACTION_COLORS = ["#4caf50", "#29b6f6", "#ffa726", "#ef5350"]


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
        episode_steps = []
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
            record = {
                "algorithm": algorithm,
                "episode": episode,
                "timestep": timestep,
                "pest_damage": round(state["pest_damage"], 2),
                "crop_health": round(state["crop_health"], 2),
                "selected_action": action,
                "treatment_name": step_info["action_name"],
                "reward": round(float(reward), 4),
                "next_pest_damage": round(float(step_info["pest_damage_next"]), 2),
                "next_crop_health": round(float(step_info["crop_health_next"]), 2),
            }
            step_records.append(record)
            episode_steps.append(record)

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
    pest_before = float(episodes["init_pest"].mean())
    pest_after = float(episodes["final_pest"].mean())
    health_before = float(episodes["init_health"].mean())
    health_after = float(episodes["final_health"].mean())
    action_counts = steps["selected_action"].value_counts()
    total_steps = len(steps)
    return {
        "episodes": int(episodes["episode"].nunique()),
        "mean_episode_reward": round(float(episodes["reward"].mean()), 2),
        "std_episode_reward": round(float(episodes["reward"].std()), 2),
        "cumulative_reward": round(float(episodes["reward"].sum()), 2),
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


def save_plots(steps: pd.DataFrame, episodes: pd.DataFrame, algorithms: list[str]):
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    fig, ax = plt.subplots(figsize=(9, 5))
    for algorithm in algorithms:
        path = (EXPERIMENT_DIR if algorithm == "TRPO" else ROOT / f"{algorithm.lower()}_experiment") / "logs" / "training_log.csv"
        if algorithm == "PPO":
            path = ROOT / "logs" / "training_log.csv"
        if path.exists():
            training = pd.read_csv(path)
            reward_column = "reward_moving_avg" if "reward_moving_avg" in training else "reward"
            ax.plot(training["timestep"], training[reward_column], label=algorithm, color=ALGORITHM_COLORS[algorithm])
    ax.set(title="Training Reward Convergence", xlabel="Training timesteps", ylabel="Episode reward")
    if ax.lines:
        ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "training_reward_convergence.png", dpi=180)
    plt.close(fig)

    metrics = {algorithm: summarize(steps[steps.algorithm == algorithm], episodes[episodes.algorithm == algorithm]) for algorithm in algorithms}
    comparison_metrics = [
        ("mean_episode_reward", "Mean episode reward"),
        ("pest_reduction_pct", "Pest reduction (%)"),
        ("health_improvement_pct", "Health improvement (%)"),
        ("average_treatment_intensity", "Treatment intensity [0-3]"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, (key, title) in zip(axes.flat, comparison_metrics):
        values = [metrics[algorithm][key] for algorithm in algorithms]
        bars = ax.bar(algorithms, values, color=[ALGORITHM_COLORS[item] for item in algorithms], width=0.6)
        ax.set_title(title)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value:.2f}", ha="center", va="bottom")
    fig.suptitle("Algorithm Comparison on Matched Held-Out Episodes")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "algorithm_comparison_dashboard.png", dpi=180)
    plt.close(fig)

    x = np.arange(4)
    width = 0.8 / len(algorithms)
    fig, ax = plt.subplots(figsize=(9, 5))
    for position, algorithm in enumerate(algorithms):
        values = [metrics[algorithm]["treatment_distribution_pct"][name] for name in ACTION_NAMES]
        ax.bar(x + (position - (len(algorithms) - 1) / 2) * width, values, width,
               label=algorithm, color=ALGORITHM_COLORS[algorithm])
    ax.set_xticks(x, ACTION_NAMES, rotation=12)
    ax.set(ylabel="Recommendation frequency (%)", title="Treatment Recommendation Distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "treatment_recommendation_distribution.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, before, after, title, ylabel in [
        (axes[0], "init_pest", "final_pest", "Pest Damage Before and After", "Pest damage (%)"),
        (axes[1], "init_health", "final_health", "Crop Health Before and After", "Crop health (%)"),
    ]:
        data, labels, colors = [], [], []
        for algorithm in algorithms:
            subset = episodes[episodes.algorithm == algorithm]
            data.extend([subset[before], subset[after]])
            labels.extend([f"{algorithm}\nBefore", f"{algorithm}\nAfter"])
            colors.extend(["#dcecf0", "#b7d6c8"])
        boxes = ax.boxplot(data, tick_labels=labels, patch_artist=True, widths=0.55)
        for box, color in zip(boxes["boxes"], colors):
            box.set_facecolor(color)
        ax.set(ylabel=ylabel, title=title)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "crop_health_and_pest_impact.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    for algorithm in algorithms:
        subset = episodes.loc[episodes.algorithm == algorithm, "reward"]
        ax.hist(subset, bins=18, density=True, histtype="step", linewidth=2,
                color=ALGORITHM_COLORS[algorithm], label=algorithm)
    ax.set(xlabel="Episode reward", ylabel="Density", title="Evaluation Episode Reward Distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "evaluation_reward_distribution.png", dpi=180)
    plt.close(fig)


def save_algorithm_plots(
    steps: pd.DataFrame,
    episodes: pd.DataFrame,
    algorithm: str,
    plots_root: Path = PLOTS_DIR,
):
    """Save the standard A-G evaluation plots for one algorithm only."""
    algorithm_dir = plots_root / algorithm.lower()
    algorithm_dir.mkdir(parents=True, exist_ok=True)
    log_dir = EXPERIMENT_DIR if algorithm == "TRPO" else ROOT / f"{algorithm.lower()}_experiment"
    training_log = log_dir / "logs" / "training_log.csv"
    color = ALGORITHM_COLORS[algorithm]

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
    ax.hist(episodes["reward"], bins=18, density=True, histtype="step", linewidth=2, color=color)
    ax.set_xlabel("Episode reward")
    ax.set_ylabel("Density")
    ax.set_title(f"G. {algorithm} Evaluation Episode Reward Distribution")
    fig.tight_layout()
    fig.savefig(algorithm_dir / "plot_g_reward_distribution.png", dpi=180)
    plt.close(fig)


def evaluate_and_compare(episodes: int = 60, seed_start: int = 10000):
    model_specs = [
        ("PPO", PPO, PPO_MODEL),
        ("TRPO", TRPO, TRPO_MODEL),
        ("DDQN", DoubleDQN, DDQN_MODEL),
    ]
    missing_models = [str(path) for _, _, path in model_specs if not path.exists()]
    if missing_models:
        raise FileNotFoundError(
            "Train PPO, TRPO, and DDQN before comparison. Missing model(s): "
            + ", ".join(missing_models)
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    all_steps, all_episodes, summaries = [], [], {}
    for algorithm, model_class, path in model_specs:
        print(f"Evaluating {algorithm} on {episodes} held-out episodes...")
        model = model_class.load(str(path), device="cpu")
        step_frame, episode_frame = evaluate_one(model, algorithm, episodes, seed_start)
        all_steps.append(step_frame)
        all_episodes.append(episode_frame)
        summaries[algorithm] = summarize(step_frame, episode_frame)

    steps = pd.concat(all_steps, ignore_index=True)
    episode_results = pd.concat(all_episodes, ignore_index=True)
    steps.to_csv(RESULTS_DIR / "evaluation_results.csv", index=False)
    episode_results.to_csv(RESULTS_DIR / "evaluation_episodes.csv", index=False)
    (RESULTS_DIR / "evaluation_metrics.json").write_text(json.dumps(summaries, indent=4), encoding="utf-8")
    rows = []
    for algorithm, summary in summaries.items():
        row = {"algorithm": algorithm, **{key: value for key, value in summary.items() if key != "treatment_distribution_pct"}}
        row.update({f"treatment_pct_{name.lower().replace(' ', '_')}": value
                    for name, value in summary["treatment_distribution_pct"].items()})
        rows.append(row)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "comparison_summary.csv", index=False)
    save_plots(steps, episode_results, [name for name, _, _ in model_specs])
    for algorithm, _, _ in model_specs:
        save_algorithm_plots(steps[steps.algorithm == algorithm], episode_results[episode_results.algorithm == algorithm], algorithm)

    ddqn_steps = steps[steps.algorithm == "DDQN"]
    ddqn_episodes = episode_results[episode_results.algorithm == "DDQN"]
    DDQN_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ddqn_steps.to_csv(DDQN_RESULTS_DIR / "evaluation_results.csv", index=False)
    ddqn_episodes.to_csv(DDQN_RESULTS_DIR / "evaluation_episodes.csv", index=False)
    (DDQN_RESULTS_DIR / "evaluation_metrics.json").write_text(
        json.dumps(summaries["DDQN"], indent=4), encoding="utf-8"
    )
    pd.DataFrame([row for row in rows if row["algorithm"] == "DDQN"]).to_csv(
        DDQN_RESULTS_DIR / "comparison_summary.csv", index=False
    )
    save_algorithm_plots(
        ddqn_steps,
        ddqn_episodes,
        "DDQN",
        plots_root=DDQN_RESULTS_DIR / "plots",
    )
    print(f"Three-algorithm comparison metrics saved to {RESULTS_DIR / 'comparison_summary.csv'}")
    print(f"Evaluation plots saved to {PLOTS_DIR}")
    print(f"DDQN individual results saved to {DDQN_RESULTS_DIR}")
    return summaries


if __name__ == "__main__":
    evaluate_and_compare()
