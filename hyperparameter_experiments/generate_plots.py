"""Generates comprehensive diagnostic and comparative figures from experiment logs."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = ROOT / "hyperparameter_experiments"
LOGS_DIR = EXP_DIR / "logs"
EVALS_DIR = EXP_DIR / "evaluations"
PLOTS_DIR = EXP_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def plot_reward_convergence():
    """Plots training return curves and moving averages for each algorithm."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
    algorithms = ["PPO", "TRPO", "DDQN"]
    colors = {"PPO": "#2a7f62", "TRPO": "#d18b2c", "DDQN": "#4969a8"}

    for idx, alg in enumerate(algorithms):
        ax = axes[idx]
        champ_log = LOGS_DIR / f"{alg}_CHAMPION_SEED_42_training_log.csv"
        if not champ_log.exists():
            # Fallback to Phase 1 baseline
            champ_log = LOGS_DIR / f"{alg}_P1_LR2_training_log.csv"

        if champ_log.exists():
            df = pd.read_csv(champ_log)
            if "timestep" in df.columns and "reward" in df.columns:
                ax.plot(df["timestep"], df["reward"], alpha=0.25, color=colors[alg], label="Episode Return")
                if "reward_ma25" in df.columns:
                    ax.plot(df["timestep"], df["reward_ma25"], color=colors[alg], linewidth=2.2, label="25-Ep Moving Avg")
        ax.set_title(f"{alg} Reward Convergence", fontsize=13, fontweight="bold")
        ax.set_xlabel("Environment Timesteps", fontsize=11)
        if idx == 0:
            ax.set_ylabel("Episode Return", fontsize=11)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="lower right")

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "reward_convergence.png", dpi=300)
    plt.close()
    print("Saved plots/reward_convergence.png")


def plot_exploration_dynamics():
    """Plots true exploration and exploitation diagnostics across algorithms."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    # 1. PPO Policy Entropy
    ax1 = axes[0, 0]
    for ent_run, color, lbl in [("PPO_P1_LR2", "#2a7f62", "Baseline (ent=0.02)"), ("PPO_P3_ENT05", "#e76f51", "Tuned (ent=0.05)")]:
        p = LOGS_DIR / f"{ent_run}_training_log.csv"
        if p.exists():
            df = pd.read_csv(p)
            if "timestep" in df.columns and "entropy_loss" in df.columns:
                entropy = -df["entropy_loss"].dropna()
                steps = df["timestep"].iloc[:len(entropy)]
                ax1.plot(steps, entropy, label=lbl, color=color, linewidth=2.0)
    ax1.set_title("PPO: Categorical Policy Entropy Dynamics", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Timesteps")
    ax1.set_ylabel("Entropy $H(\\pi)$")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend()

    # 2. TRPO Empirical KL Divergence
    ax2 = axes[0, 1]
    for kl_run, color, lbl in [("TRPO_P1_LR2", "#d18b2c", "Baseline (target_kl=0.01)"), ("TRPO_P3_KL03", "#9b5de5", "Tuned (target_kl=0.03)")]:
        p = LOGS_DIR / f"{kl_run}_training_log.csv"
        if p.exists():
            df = pd.read_csv(p)
            if "timestep" in df.columns and "kl_divergence" in df.columns:
                kl = df["kl_divergence"].dropna()
                steps = df["timestep"].iloc[:len(kl)]
                ax2.plot(steps, kl, label=lbl, color=color, linewidth=2.0)
    ax2.set_title("TRPO: Empirical KL Divergence (Trust Region Constraint)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Timesteps")
    ax2.set_ylabel("Empirical $D_{KL}(\\pi_{old} \\parallel \\pi)$")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend()

    # 3. DDQN Epsilon Decay
    ax3 = axes[1, 0]
    for eps_run, color, lbl in [("DDQN_P1_LR2", "#4969a8", "Baseline (frac=0.30)"), ("DDQN_P3_EPS50", "#2a9d8f", "Tuned (frac=0.50)")]:
        p = LOGS_DIR / f"{eps_run}_training_log.csv"
        if p.exists():
            df = pd.read_csv(p)
            if "timestep" in df.columns and "epsilon" in df.columns:
                eps = df["epsilon"].dropna()
                steps = df["timestep"].iloc[:len(eps)]
                ax3.plot(steps, eps, label=lbl, color=color, linewidth=2.2)
    ax3.set_title("DDQN: Epsilon-Greedy Exploration Schedule", fontsize=12, fontweight="bold")
    ax3.set_xlabel("Timesteps")
    ax3.set_ylabel("Exploration Probability $\\epsilon$")
    ax3.grid(True, linestyle="--", alpha=0.5)
    ax3.legend()

    # 4. DDQN Loss & TD Error
    ax4 = axes[1, 1]
    champ_log = LOGS_DIR / "DDQN_CHAMPION_SEED_42_training_log.csv"
    if not champ_log.exists():
        champ_log = LOGS_DIR / "DDQN_P1_LR2_training_log.csv"
    if champ_log.exists():
        df = pd.read_csv(champ_log)
        if "timestep" in df.columns and "q_loss" in df.columns:
            loss = df["q_loss"].dropna()
            steps = df["timestep"].iloc[:len(loss)]
            ax4.plot(steps, loss, color="#4969a8", label="Q-Learning Loss (Smooth L1)", linewidth=1.8)
            if "td_error" in df.columns:
                td = df["td_error"].dropna()
                ax4.plot(steps, td, color="#e63946", linestyle="--", label="Estimated TD Error", linewidth=1.5)
    ax4.set_title("DDQN: Q-Learning Loss and Bellman Error", fontsize=12, fontweight="bold")
    ax4.set_xlabel("Timesteps")
    ax4.set_ylabel("Loss / TD Error")
    ax4.grid(True, linestyle="--", alpha=0.5)
    ax4.legend()

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "exploration_dynamics.png", dpi=300)
    plt.close()
    print("Saved plots/exploration_dynamics.png")


def plot_hyperparameter_comparison():
    """Generates comparison bar charts across Phase 1 learning rates."""
    val_csv = EVALS_DIR / "validation_results.csv"
    if not val_csv.exists():
        return
    df = pd.read_csv(val_csv)
    df_p1 = df[df["phase"] == "phase1_lr"]
    if df_p1.empty:
        return

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    metrics = [
        ("mean_episode_reward", "Validation Reward", axes[0]),
        ("pest_reduction_pct", "Pest Reduction (%)", axes[1]),
        ("agricultural_success_rate_pct", "Agricultural Success (%)", axes[2]),
    ]

    for col, title, ax in metrics:
        grouped = df_p1.pivot(index="param_learning_rate", columns="algorithm", values=col)
        grouped.plot(kind="bar", ax=ax, colormap="viridis", edgecolor="black", alpha=0.85)
        ax.set_title(f"Phase 1: {title} by Learning Rate", fontsize=12, fontweight="bold")
        ax.set_xlabel("Learning Rate")
        ax.set_ylabel(title)
        ax.grid(True, linestyle="--", alpha=0.5, axis="y")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=0)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "hyperparameter_comparison.png", dpi=300)
    plt.close()
    print("Saved plots/hyperparameter_comparison.png")


def plot_baseline_vs_optimized():
    """Generates comparative bars for Baseline vs Optimized on Held-Out Split."""
    final_csv = EVALS_DIR / "final_heldout_comparison.csv"
    if not final_csv.exists():
        return
    df = pd.read_csv(final_csv)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    metrics = [
        ("mean_episode_reward", "Episode Reward", axes[0]),
        ("agricultural_success_rate_pct", "Agricultural Success Rate (%)", axes[1]),
        ("pest_reduction_pct", "Pest Reduction (%)", axes[2]),
    ]

    for col, title, ax in metrics:
        grouped = df.pivot(index="algorithm", columns="model_type", values=col)
        grouped.plot(kind="bar", ax=ax, color=["#a8dadc", "#1d3557"], edgecolor="black", alpha=0.9)
        ax.set_title(f"Final Held-Out: {title}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Algorithm")
        ax.set_ylabel(title)
        ax.grid(True, linestyle="--", alpha=0.5, axis="y")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=0)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "baseline_vs_optimized.png", dpi=300)
    plt.close()
    print("Saved plots/baseline_vs_optimized.png")


if __name__ == "__main__":
    plot_reward_convergence()
    plot_exploration_dynamics()
    plot_hyperparameter_comparison()
    plot_baseline_vs_optimized()
