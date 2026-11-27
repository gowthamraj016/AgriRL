"""
AgriRL: Adaptive Pest Management via Vision-Inspired Reinforcement Learning
Evaluation Module: Unseen Evaluation, Metrics Computation, and Adaptive Graph Generation

This module evaluates PPO or SAC policies on an UNSEEN evaluation split of
agriculture_dataset.csv across multi-step sequential episodes.

Key Requirements:
1. Separate evaluation environment (mode='eval' on unseen data partition).
2. Step-by-step transition logging saved to results/evaluation_results.csv.
3. Computation of all 12 required metrics saved to results/evaluation_summary.csv.
4. Generation of all 7 required graphs saved to results/plots/:
   - Graph A: selected algorithm's training reward convergence
   - Graph B: Treatment recommendation distribution
   - Graph C: Pest damage before vs after
   - Graph D: Crop health before vs after
   - Graph E: Treatment intensity vs pest severity
   - Graph F: Pest severity vs recommended treatment (Key Adaptive Behavior Graph)
   - Graph G: Reward distribution
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import gymnasium as gym

from stable_baselines3 import PPO
from stable_baselines3 import SAC
from agrirl_env import AgGymEnv
from sac_experiment.sac_discrete_adapter import DiscreteTreatmentActionWrapper

# Clean visual aesthetics for scientific publication
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#cccccc"
plt.rcParams["axes.linewidth"] = 0.8


def resolve_model_path(
    path: str = "models/agrirl_ppo_improved.zip",
    algorithm: str = "PPO",
) -> str:
    candidates = [path, os.path.join("AgriRL", path), os.path.join("..", path)]
    if algorithm == "PPO":
        candidates.extend(
            [
                "models/agrirl_ppo_improved.zip",
                "AgriRL/models/agrirl_ppo_improved.zip",
                "results/ppo_agrirl_model.zip",
            ]
        )
    for c in candidates:
        if os.path.exists(c):
            return c
    raise FileNotFoundError(f"Could not locate trained model at {path}.")


def evaluate_unseen_environment(
    model_path: str = None,
    num_episodes: int = 60,
    eval_seed_start: int = 10000,
    results_dir: str = None,
    plots_dir: str = None,
    algorithm: str = "PPO",
):
    algorithm = algorithm.upper()
    if algorithm not in ("PPO", "SAC"):
        raise ValueError(f"Unsupported algorithm {algorithm!r}; choose PPO or SAC")
    model_path = model_path or (
        "models/agrirl_ppo_improved.zip"
        if algorithm == "PPO"
        else os.path.join("sac_experiment", "models", "agrirl_sac.zip")
    )
    results_dir = results_dir or (
        "results" if algorithm == "PPO" else os.path.join("sac_experiment", "results")
    )
    plots_dir = plots_dir or os.path.join(results_dir, "plots")
    print("=" * 75)
    print(f" AgriRL: Unseen Sequential Evaluation of Trained {algorithm} Model")
    print("=" * 75)

    actual_model_path = resolve_model_path(model_path, algorithm=algorithm)
    print(f"Loading trained {algorithm} model from: {actual_model_path}")

    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    # 1. Instantiate separate evaluation environment on unseen data partition
    eval_env = AgGymEnv(mode="eval", seed=eval_seed_start)
    policy_env = (
        DiscreteTreatmentActionWrapper(eval_env) if algorithm == "SAC" else eval_env
    )
    model = (
        SAC.load(actual_model_path, env=policy_env, device="cpu")
        if algorithm == "SAC"
        else PPO.load(actual_model_path, device="cpu")
    )

    step_records = []
    episode_summaries = []

    print(f"\nRunning {num_episodes} sequential evaluation episodes on held-out field conditions...")

    for ep in range(1, num_episodes + 1):
        ep_seed = eval_seed_start + ep
        obs, info = eval_env.reset(seed=ep_seed)
        done = False
        ep_reward = 0.0
        actions_in_ep = []

        init_pest = info["pest_damage"]
        init_health = info["crop_health"]

        t = 0
        while not done:
            t += 1
            # Deterministic policy recommendation
            action, _ = model.predict(obs, deterministic=True)
            action = (
                int(np.argmax(np.asarray(action, dtype=np.float32)))
                if algorithm == "SAC"
                else int(action)
            )
            actions_in_ep.append(action)

            # Record pre-transition state features
            st = eval_env.state
            cur_pest = st["pest_damage"]
            cur_health = st["crop_health"]
            cur_temp = st["temperature"]
            cur_hum = st["humidity"]
            cur_soil = st["soil_moisture"]
            cur_ndvi = st["ndvi"]
            cur_stage = st["crop_growth_stage"]
            cur_hotspot = st["pest_hotspots"]

            obs, reward, terminated, truncated, step_info = eval_env.step(action)
            ep_reward += reward
            done = terminated or truncated

            next_pest = step_info["pest_damage_next"]
            next_health = step_info["crop_health_next"]

            step_records.append({
                "episode": ep,
                "timestep": t,
                "pest_damage": round(cur_pest, 2),
                "crop_health": round(cur_health, 2),
                "temperature": round(cur_temp, 2),
                "humidity": round(cur_hum, 2),
                "soil_moisture": round(cur_soil, 2),
                "ndvi": round(cur_ndvi, 3),
                "crop_growth_stage": int(cur_stage),
                "pest_hotspots": int(cur_hotspot),
                "selected_action": action,
                "treatment_name": step_info["action_name"],
                "reward": round(reward, 4),
                "next_pest_damage": round(next_pest, 2),
                "next_crop_health": round(next_health, 2),
            })

        # Calculate treatment changes in this episode
        treatment_changes = sum(1 for i in range(1, len(actions_in_ep)) if actions_in_ep[i] != actions_in_ep[i - 1])

        episode_summaries.append({
            "episode": ep,
            "reward": ep_reward,
            "length": t,
            "init_pest": init_pest,
            "final_pest": step_records[-1]["next_pest_damage"],
            "init_health": init_health,
            "final_health": step_records[-1]["next_crop_health"],
            "treatment_changes": treatment_changes,
            "avg_intensity": float(np.mean(actions_in_ep))
        })

    eval_df = pd.DataFrame(step_records)
    ep_df = pd.DataFrame(episode_summaries)

    # Save detailed evaluation transitions
    eval_csv_path = os.path.join(results_dir, "evaluation_results.csv")
    eval_df.to_csv(eval_csv_path, index=False)
    print(f"\n[Saved] Detailed step transitions saved to: {eval_csv_path} ({len(eval_df)} steps)")

    # 2. Compute the 12 Required Performance Metrics
    mean_ep_reward = float(ep_df["reward"].mean())
    std_ep_reward = float(ep_df["reward"].std())
    cum_reward = float(ep_df["reward"].sum())

    mean_pest_before = float(ep_df["init_pest"].mean())
    mean_pest_after = float(ep_df["final_pest"].mean())
    pest_reduction_pct = float(((mean_pest_before - mean_pest_after) / mean_pest_before) * 100.0) if mean_pest_before > 0 else 0.0

    mean_health_before = float(ep_df["init_health"].mean())
    mean_health_after = float(ep_df["final_health"].mean())
    health_improvement_pct = float(((mean_health_after - mean_health_before) / mean_health_before) * 100.0) if mean_health_before > 0 else 0.0

    avg_treatment_intensity = float(eval_df["selected_action"].mean())

    action_counts = eval_df["selected_action"].value_counts().to_dict()
    total_steps = len(eval_df)
    treatment_dist = {
        AgGymEnv.ACTION_NAMES[i]: round((action_counts.get(i, 0) / total_steps) * 100.0, 2)
        for i in range(4)
    }

    avg_treatment_changes = float(ep_df["treatment_changes"].mean())

    summary_metrics = {
        "Metric": [
            "1. Mean Episode Reward",
            "2. Standard Deviation of Reward",
            "3. Cumulative Reward (Evaluation Set)",
            "4. Mean Pest Damage Before Management (%)",
            "5. Mean Pest Damage After Management (%)",
            "6. Pest Damage Reduction Percentage (%)",
            "7. Mean Crop Health Before Management (%)",
            "8. Mean Crop Health After Management (%)",
            "9. Crop Health Improvement Percentage (%)",
            "10. Average Treatment Intensity [0-3]",
            "11. Treatment Recommendation Distribution",
            "12. Number of Treatment Changes per Episode"
        ],
        "Value": [
            f"{mean_ep_reward:.2f}",
            f"{std_ep_reward:.2f}",
            f"{cum_reward:.2f}",
            f"{mean_pest_before:.2f}%",
            f"{mean_pest_after:.2f}%",
            f"{pest_reduction_pct:.2f}%",
            f"{mean_health_before:.2f}%",
            f"{mean_health_after:.2f}%",
            f"{health_improvement_pct:+.2f}%",
            f"{avg_treatment_intensity:.2f}",
            str(treatment_dist),
            f"{avg_treatment_changes:.2f}"
        ]
    }
    summary_df = pd.DataFrame(summary_metrics)
    summary_csv_path = os.path.join(results_dir, "evaluation_summary.csv")
    summary_df.to_csv(summary_csv_path, index=False)
    print(f"[Saved] Summary performance metrics saved to: {summary_csv_path}")

    # Also save structured JSON
    metrics_json = {
        "algorithm": algorithm,
        "episodes": num_episodes,
        "mean_episode_reward": round(mean_ep_reward, 2),
        "std_episode_reward": round(std_ep_reward, 2),
        "cumulative_reward": round(cum_reward, 2),
        "mean_pest_before": round(mean_pest_before, 2),
        "mean_pest_after": round(mean_pest_after, 2),
        "pest_reduction_pct": round(pest_reduction_pct, 2),
        "mean_health_before": round(mean_health_before, 2),
        "mean_health_after": round(mean_health_after, 2),
        "health_improvement_pct": round(health_improvement_pct, 2),
        "average_treatment_intensity": round(avg_treatment_intensity, 2),
        "treatment_distribution_pct": treatment_dist,
        "treatment_changes_per_episode": round(avg_treatment_changes, 2)
    }
    with open(os.path.join(results_dir, "evaluation_metrics.json"), "w") as f:
        json.dump(metrics_json, f, indent=4)

    # Print Formatted Evaluation Report
    print("\n" + "=" * 75)
    print("             AGRIRL EVALUATION PERFORMANCE SUMMARY")
    print("=" * 75)
    for row in summary_df.itertuples():
        print(f" {row.Metric:45s} | {row.Value}")
    print("=" * 75 + "\n")

    # 3. Generate All 7 Required Graphs
    generate_all_plots(
        eval_df,
        ep_df,
        treatment_dist,
        plots_dir,
        algorithm=algorithm,
    )

    eval_env.close()
    return metrics_json


def generate_all_plots(
    eval_df: pd.DataFrame,
    ep_df: pd.DataFrame,
    treatment_dist: dict,
    plots_dir: str,
    algorithm: str = "PPO",
):
    """Creates the 7 individual scientific figures and an integrated dashboard."""

    training_log_name = (
        "training_log.csv" if algorithm == "PPO" else "training_log.csv"
    )
    log_candidates = [
        os.path.join("logs", training_log_name),
        os.path.join("sac_experiment", "logs", training_log_name),
        os.path.join("AgriRL", "logs", training_log_name),
        os.path.join("results", training_log_name),
    ]
    training_log_path = next((p for p in log_candidates if os.path.exists(p)), None)

    # -------------------------------------------------------------
    # Plot A: Training Reward Convergence
    # -------------------------------------------------------------
    fig_a, ax_a = plt.subplots(figsize=(8, 5), dpi=300)
    if training_log_path:
        log_df = pd.read_csv(training_log_path)
        ax_a.plot(log_df["timestep"], log_df["reward"], color="#90caf9", alpha=0.35, label="Raw Episode Reward")
        ax_a.plot(log_df["timestep"], log_df["reward_moving_avg"], color="#0d47a1", linewidth=2.5, label=f"{algorithm} Moving Average (25 ep)")
        ax_a.set_xlabel("Training Timesteps", fontsize=11, fontweight="bold")
        ax_a.set_ylabel("Episode Reward", fontsize=11, fontweight="bold")
        ax_a.set_title(f"A. {algorithm} Training Reward Convergence on AgGym", fontsize=13, fontweight="bold", pad=12)
        ax_a.legend(loc="lower right", frameon=True)
    else:
        ax_a.plot(ep_df["episode"], ep_df["reward"], color="#0d47a1", linewidth=2)
        ax_a.set_title("A. Evaluation Episode Returns", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plot_a_path = os.path.join(plots_dir, "plot_a_training_reward_convergence.png")
    fig_a.savefig(plot_a_path)
    plt.close(fig_a)
    print(f"[Plot A] Training convergence plot saved to: {plot_a_path}")

    # -------------------------------------------------------------
    # Plot B: Treatment Recommendation Distribution
    # -------------------------------------------------------------
    fig_b, ax_b = plt.subplots(figsize=(8, 5), dpi=300)
    actions = list(treatment_dist.keys())
    percentages = list(treatment_dist.values())
    colors = ["#4caf50", "#29b6f6", "#ffa726", "#ef5350"]
    bars = ax_b.bar(actions, percentages, color=colors, width=0.55, edgecolor="#222222", linewidth=1.1)
    ax_b.set_ylabel("Recommendation Frequency (%)", fontsize=11, fontweight="bold")
    ax_b.set_title(f"B. {algorithm} Treatment Recommendation Distribution", fontsize=13, fontweight="bold", pad=12)
    ax_b.set_ylim(0, max(percentages) + 12 if percentages else 100)
    for bar in bars:
        h = bar.get_height()
        ax_b.text(bar.get_x() + bar.get_width() / 2.0, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
    plt.tight_layout()
    plot_b_path = os.path.join(plots_dir, "plot_b_treatment_recommendation_distribution.png")
    fig_b.savefig(plot_b_path)
    plt.close(fig_b)
    print(f"[Plot B] Treatment distribution plot saved to: {plot_b_path}")

    # -------------------------------------------------------------
    # Plot C: Pest Damage Before vs After
    # -------------------------------------------------------------
    fig_c, ax_c = plt.subplots(figsize=(8, 5), dpi=300)
    pest_data = [ep_df["init_pest"], ep_df["final_pest"]]
    bp = ax_c.boxplot(pest_data, tick_labels=["Before Management", f"After {algorithm} Management"], patch_artist=True, widths=0.45)
    bp['boxes'][0].set_facecolor('#ffcdd2')
    bp['boxes'][1].set_facecolor('#c8e6c9')
    for box in bp['boxes']:
        box.set_edgecolor("#222222")
    ax_c.set_ylabel("Pest Damage Severity (%)", fontsize=11, fontweight="bold")
    reduction = ((ep_df['init_pest'].mean() - ep_df['final_pest'].mean()) / ep_df['init_pest'].mean()) * 100.0
    ax_c.set_title(f"C. Pest Damage Reduction (Mean: {ep_df['init_pest'].mean():.1f}% -> {ep_df['final_pest'].mean():.1f}%, -{reduction:.1f}%)",
                   fontsize=12, fontweight="bold", pad=12)
    plt.tight_layout()
    plot_c_path = os.path.join(plots_dir, "plot_c_pest_damage_before_vs_after.png")
    fig_c.savefig(plot_c_path)
    plt.close(fig_c)
    print(f"[Plot C] Pest damage before vs after saved to: {plot_c_path}")

    # -------------------------------------------------------------
    # Plot D: Crop Health Before vs After
    # -------------------------------------------------------------
    fig_d, ax_d = plt.subplots(figsize=(8, 5), dpi=300)
    health_data = [ep_df["init_health"], ep_df["final_health"]]
    bh = ax_d.boxplot(health_data, tick_labels=["Before Management", f"After {algorithm} Management"], patch_artist=True, widths=0.45)
    bh['boxes'][0].set_facecolor('#ffe0b2')
    bh['boxes'][1].set_facecolor('#b2dfdb')
    for box in bh['boxes']:
        box.set_edgecolor("#222222")
    ax_d.set_ylabel("Crop Health Score (%)", fontsize=11, fontweight="bold")
    gain = ((ep_df['final_health'].mean() - ep_df['init_health'].mean()) / ep_df['init_health'].mean()) * 100.0
    ax_d.set_title(f"D. Crop Health Maintenance (Mean: {ep_df['init_health'].mean():.1f}% -> {ep_df['final_health'].mean():.1f}%, +{gain:.1f}%)",
                   fontsize=12, fontweight="bold", pad=12)
    plt.tight_layout()
    plot_d_path = os.path.join(plots_dir, "plot_d_crop_health_before_vs_after.png")
    fig_d.savefig(plot_d_path)
    plt.close(fig_d)
    print(f"[Plot D] Crop health before vs after saved to: {plot_d_path}")

    # -------------------------------------------------------------
    # Plot E: Treatment Intensity vs Pest Severity
    # -------------------------------------------------------------
    fig_e, ax_e = plt.subplots(figsize=(8, 5), dpi=300)
    # Bin pest damage into ranges [0-20], [20-40], [40-60], [60-80], [80-100]
    bins = [0, 20, 40, 60, 80, 100]
    labels = ["0-20% (Very Low)", "20-40% (Low)", "40-60% (Moderate)", "60-80% (High)", "80-100% (Severe)"]
    eval_df["pest_bin"] = pd.cut(eval_df["pest_damage"], bins=bins, labels=labels, include_lowest=True)
    intensity_by_pest = eval_df.groupby("pest_bin", observed=False)["selected_action"].mean()

    ax_e.plot(labels, intensity_by_pest.values, marker="s", markersize=8, color="#6a1b9a", linewidth=2.5)
    ax_e.fill_between(labels, 0, intensity_by_pest.values, color="#e1bee7", alpha=0.4)
    ax_e.set_ylabel("Average Treatment Intensity [0-3]", fontsize=11, fontweight="bold")
    ax_e.set_xlabel("Observed Pest Severity Bin", fontsize=11, fontweight="bold")
    ax_e.set_ylim(-0.1, 3.1)
    ax_e.set_title("E. Treatment Intensity vs Pest Severity (Adaptive Scaling)", fontsize=13, fontweight="bold", pad=12)
    plt.xticks(rotation=15)
    plt.tight_layout()
    plot_e_path = os.path.join(plots_dir, "plot_e_treatment_intensity_vs_pest_severity.png")
    fig_e.savefig(plot_e_path)
    plt.close(fig_e)
    print(f"[Plot E] Treatment intensity vs pest severity saved to: {plot_e_path}")

    # -------------------------------------------------------------
    # Plot F: Pest Severity vs recommended treatment (KEY ADAPTIVE GRAPH)
    # -------------------------------------------------------------
    fig_f, ax_f = plt.subplots(figsize=(9, 5.5), dpi=300)
    # Stacked percentage bar chart of actions across pest severity brackets
    ct = pd.crosstab(eval_df["pest_bin"], eval_df["treatment_name"], normalize="index") * 100.0
    # Ensure standard order of actions
    order = ["No Treatment", "Low Treatment", "Medium Treatment", "High Treatment"]
    ordered_cols = [c for c in order if c in ct.columns]
    ct = ct[ordered_cols]

    color_map = {
        "No Treatment": "#4caf50",
        "Low Treatment": "#29b6f6",
        "Medium Treatment": "#ffa726",
        "High Treatment": "#ef5350"
    }
    use_colors = [color_map[c] for c in ct.columns]
    ct.plot(kind="bar", stacked=True, color=use_colors, edgecolor="#222222", linewidth=0.8, ax=ax_f, width=0.6)

    ax_f.set_ylabel("Treatment Recommendation Share (%)", fontsize=11, fontweight="bold")
    ax_f.set_xlabel("Observed Pest Severity Level", fontsize=11, fontweight="bold")
    ax_f.set_title(f"F. Adaptive Policy: Pest Severity vs {algorithm} Recommended Treatment", fontsize=13, fontweight="bold", pad=12)
    ax_f.legend(title=f"{algorithm} Treatment", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)
    plt.xticks(rotation=15)
    plt.tight_layout()
    plot_f_path = os.path.join(
        plots_dir, f"plot_f_pest_severity_vs_{algorithm.lower()}_treatment.png"
    )
    fig_f.savefig(plot_f_path)
    plt.close(fig_f)
    print(f"[Plot F] Adaptive behavior graph saved to: {plot_f_path}")

    # -------------------------------------------------------------
    # Plot G: Reward Distribution
    # -------------------------------------------------------------
    fig_g, ax_g = plt.subplots(figsize=(8, 5), dpi=300)
    sns.histplot(eval_df["reward"], kde=True, color="#00897b", bins=30, ax=ax_g, edgecolor="#222222")
    ax_g.axvline(eval_df["reward"].mean(), color="#d32f2f", linestyle="--", linewidth=2, label=f"Mean Step Reward ({eval_df['reward'].mean():.2f})")
    ax_g.set_xlabel("Step Reward Value", fontsize=11, fontweight="bold")
    ax_g.set_ylabel("Frequency Count", fontsize=11, fontweight="bold")
    ax_g.set_title("G. Distribution of Step Rewards across Evaluation Episodes", fontsize=13, fontweight="bold", pad=12)
    ax_g.legend(loc="upper right", frameon=True)
    plt.tight_layout()
    plot_g_path = os.path.join(plots_dir, "plot_g_reward_distribution.png")
    fig_g.savefig(plot_g_path)
    plt.close(fig_g)
    print(f"[Plot G] Reward distribution plot saved to: {plot_g_path}")

    # -------------------------------------------------------------
    # UNIFIED DASHBOARD: 6-Panel Scientific Summary Figure
    # -------------------------------------------------------------
    fig, axs = plt.subplots(3, 2, figsize=(16, 15), dpi=300)
    fig.suptitle(f"AgriRL: Adaptive Sequential Pest Management - {algorithm} Evaluation Dashboard", fontsize=16, fontweight="bold", y=0.99)

    # Panel 1: Convergence
    if training_log_path:
        log_df = pd.read_csv(training_log_path)
        axs[0, 0].plot(log_df["timestep"], log_df["reward_moving_avg"], color="#0d47a1", linewidth=2.0)
        axs[0, 0].set_xlabel("Timesteps")
        axs[0, 0].set_ylabel("Episode Reward (MA 25)")
        axs[0, 0].set_title(f"(A) {algorithm} Training Convergence")
    else:
        axs[0, 0].plot(ep_df["reward"], color="#0d47a1")
        axs[0, 0].set_title("(A) Evaluation Episode Returns")

    # Panel 2: Treatment Distribution
    axs[0, 1].bar(actions, percentages, color=colors, edgecolor="#222222", width=0.55)
    axs[0, 1].set_ylabel("Frequency (%)")
    axs[0, 1].set_title("(B) Overall Treatment Recommendation Distribution")
    for i, p in enumerate(percentages):
        axs[0, 1].text(i, p + 1.0, f"{p:.1f}%", ha="center", fontsize=9, fontweight="bold")

    # Panel 3: Pest Reduction Boxplot
    bp_d = axs[1, 0].boxplot(pest_data, tick_labels=["Before", "After"], patch_artist=True, widths=0.45)
    bp_d['boxes'][0].set_facecolor('#ffcdd2')
    bp_d['boxes'][1].set_facecolor('#c8e6c9')
    axs[1, 0].set_ylabel("Pest Damage (%)")
    axs[1, 0].set_title(f"(C) Pest Damage (Reduction: {reduction:.1f}%)")

    # Panel 4: Crop Health Boxplot
    bh_d = axs[1, 1].boxplot(health_data, tick_labels=["Before", "After"], patch_artist=True, widths=0.45)
    bh_d['boxes'][0].set_facecolor('#ffe0b2')
    bh_d['boxes'][1].set_facecolor('#b2dfdb')
    axs[1, 1].set_ylabel("Crop Health (%)")
    axs[1, 1].set_title(f"(D) Crop Health (Gain: {gain:+.1f}%)")

    # Panel 5: Adaptive Policy (Pest Severity vs Treatment Action)
    ct.plot(kind="bar", stacked=True, color=use_colors, edgecolor="#222222", linewidth=0.8, ax=axs[2, 0], width=0.6, legend=False)
    axs[2, 0].set_ylabel("Share (%)")
    axs[2, 0].set_xlabel("Pest Severity Bin")
    axs[2, 0].set_title("(E) Adaptive Policy by Pest Severity")
    axs[2, 0].tick_params(axis='x', rotation=15)

    # Panel 6: Reward Distribution
    sns.histplot(eval_df["reward"], kde=True, color="#00897b", bins=25, ax=axs[2, 1], edgecolor="#222222")
    axs[2, 1].set_xlabel("Step Reward")
    axs[2, 1].set_ylabel("Count")
    axs[2, 1].set_title("(F) Step Reward Distribution")

    plt.tight_layout(rect=[0, 0.02, 1, 0.97])
    dash_path = os.path.join(plots_dir, "evaluation_summary_dashboard.png")
    fig.savefig(dash_path)
    # Also save to results_dir for top-level access
    root_dash = os.path.join(os.path.dirname(plots_dir), "evaluation_summary_dashboard.png")
    fig.savefig(root_dash)
    plt.close(fig)
    print(f"[Dashboard Saved] Unified evaluation dashboard saved to: {dash_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=("PPO", "SAC"), default="PPO")
    parser.add_argument("--episodes", type=int, default=60)
    parser.add_argument("--model-path")
    args = parser.parse_args()
    evaluate_unseen_environment(
        algorithm=args.algorithm,
        num_episodes=args.episodes,
        model_path=args.model_path,
    )
