"""Master orchestrator executing the 5-phase AgriRL hyperparameter optimization suite."""

from __future__ import annotations

import json
import time
from pathlib import Path
import pandas as pd
import numpy as np

import sys
ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = ROOT / "hyperparameter_experiments"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EXP_DIR))

from experiment_runner import run_single_experiment
from evaluator import evaluate_policy
from stable_baselines3 import PPO
from sb3_contrib import TRPO
from ddqn_experiment.train_ddqn import DoubleDQN

TIMESTEPS_PHASE1 = 25000
TIMESTEPS_PHASE2 = 25000
TIMESTEPS_PHASE3 = 30000
TIMESTEPS_PHASE4 = 40000


def run_phase1_learning_rates() -> Dict[str, str]:
    """Phase 1: Isolated Learning Rate Screening."""
    print("\n#######################################################")
    print(">>> STARTING PHASE 1: ISOLATED LEARNING RATE SCREENING")
    print("#######################################################")

    # Baseline fixed parameters
    ppo_base = {"batch_size": 64, "n_steps": 512, "n_epochs": 10, "gamma": 0.99, "gae_lambda": 0.95, "clip_range": 0.20, "ent_coef": 0.02, "net_arch": [64, 64]}
    trpo_base = {"batch_size": 128, "n_steps": 1024, "gamma": 0.99, "gae_lambda": 0.95, "target_kl": 0.01, "cg_max_steps": 15, "n_critic_updates": 10, "net_arch": [64, 64]}
    ddqn_base = {"batch_size": 64, "buffer_size": 50000, "learning_starts": 1000, "gamma": 0.99, "train_freq": 4, "gradient_steps": 1, "target_update_interval": 500, "exploration_fraction": 0.30, "exploration_final_eps": 0.05, "net_arch": [64, 64]}

    p1_runs = [
        # PPO
        ("PPO_P1_LR1", "PPO", {**ppo_base, "learning_rate": 1e-4}),
        ("PPO_P1_LR2", "PPO", {**ppo_base, "learning_rate": 3e-4}),
        ("PPO_P1_LR3", "PPO", {**ppo_base, "learning_rate": 1e-3}),
        # TRPO
        ("TRPO_P1_LR1", "TRPO", {**trpo_base, "learning_rate": 3e-4}),
        ("TRPO_P1_LR2", "TRPO", {**trpo_base, "learning_rate": 1e-3}),
        ("TRPO_P1_LR3", "TRPO", {**trpo_base, "learning_rate": 3e-3}),
        # DDQN
        ("DDQN_P1_LR1", "DDQN", {**ddqn_base, "learning_rate": 3e-4}),
        ("DDQN_P1_LR2", "DDQN", {**ddqn_base, "learning_rate": 1e-3}),
        ("DDQN_P1_LR3", "DDQN", {**ddqn_base, "learning_rate": 3e-3}),
    ]

    for run_id, alg, cfg in p1_runs:
        run_single_experiment(run_id, alg, "phase1_lr", cfg, timesteps=TIMESTEPS_PHASE1, seed=42)

    # Analyze Phase 1 results to select top LR for each algorithm
    df = pd.read_csv(EXP_DIR / "evaluations" / "validation_results.csv")
    df_p1 = df[df["phase"] == "phase1_lr"]

    best_lrs = {}
    for alg in ["PPO", "TRPO", "DDQN"]:
        sub = df_p1[df_p1["algorithm"] == alg]
        # Multi-objective selection score: reward + 0.5 * pest_reduction + 0.3 * ag_success
        sub = sub.copy()
        sub["score"] = sub["mean_episode_reward"] + 0.5 * sub["pest_reduction_pct"] + 0.3 * sub["agricultural_success_rate_pct"]
        best_row = sub.sort_values(by="score", ascending=False).iloc[0]
        best_lr = float(best_row["param_learning_rate"])
        best_lrs[alg] = best_lr
        print(f"[{alg}] Phase 1 Selected Best Learning Rate: {best_lr} (Score: {best_row['score']:.2f})")

    return best_lrs


def run_phase2_batch_gamma(best_lrs: Dict[str, float]) -> Dict[str, Dict[str, Any]]:
    """Phase 2: Batch Size & Horizon Discount."""
    print("\n#######################################################")
    print(">>> STARTING PHASE 2: BATCH SIZE & HORIZON DISCOUNT")
    print("#######################################################")

    p2_runs = [
        # PPO
        ("PPO_P2_BS32", "PPO", {"learning_rate": best_lrs["PPO"], "batch_size": 32, "n_steps": 512, "n_epochs": 10, "gamma": 0.99, "gae_lambda": 0.95, "clip_range": 0.20, "ent_coef": 0.02, "net_arch": [64, 64]}),
        ("PPO_P2_BS128", "PPO", {"learning_rate": best_lrs["PPO"], "batch_size": 128, "n_steps": 512, "n_epochs": 10, "gamma": 0.99, "gae_lambda": 0.95, "clip_range": 0.20, "ent_coef": 0.02, "net_arch": [64, 64]}),
        ("PPO_P2_G95", "PPO", {"learning_rate": best_lrs["PPO"], "batch_size": 64, "n_steps": 512, "n_epochs": 10, "gamma": 0.95, "gae_lambda": 0.95, "clip_range": 0.20, "ent_coef": 0.02, "net_arch": [64, 64]}),
        # TRPO
        ("TRPO_P2_BS64", "TRPO", {"learning_rate": best_lrs["TRPO"], "batch_size": 64, "n_steps": 1024, "gamma": 0.99, "gae_lambda": 0.95, "target_kl": 0.01, "cg_max_steps": 15, "n_critic_updates": 10, "net_arch": [64, 64]}),
        ("TRPO_P2_BS256", "TRPO", {"learning_rate": best_lrs["TRPO"], "batch_size": 256, "n_steps": 1024, "gamma": 0.99, "gae_lambda": 0.95, "target_kl": 0.01, "cg_max_steps": 15, "n_critic_updates": 10, "net_arch": [64, 64]}),
        ("TRPO_P2_G95", "TRPO", {"learning_rate": best_lrs["TRPO"], "batch_size": 128, "n_steps": 1024, "gamma": 0.95, "gae_lambda": 0.95, "target_kl": 0.01, "cg_max_steps": 15, "n_critic_updates": 10, "net_arch": [64, 64]}),
        # DDQN
        ("DDQN_P2_BS32", "DDQN", {"learning_rate": best_lrs["DDQN"], "batch_size": 32, "buffer_size": 50000, "learning_starts": 1000, "gamma": 0.99, "train_freq": 4, "gradient_steps": 1, "target_update_interval": 500, "exploration_fraction": 0.30, "exploration_final_eps": 0.05, "net_arch": [64, 64]}),
        ("DDQN_P2_BS128", "DDQN", {"learning_rate": best_lrs["DDQN"], "batch_size": 128, "buffer_size": 50000, "learning_starts": 1000, "gamma": 0.99, "train_freq": 4, "gradient_steps": 1, "target_update_interval": 500, "exploration_fraction": 0.30, "exploration_final_eps": 0.05, "net_arch": [64, 64]}),
        ("DDQN_P2_G95", "DDQN", {"learning_rate": best_lrs["DDQN"], "batch_size": 64, "buffer_size": 50000, "learning_starts": 1000, "gamma": 0.95, "train_freq": 4, "gradient_steps": 1, "target_update_interval": 500, "exploration_fraction": 0.30, "exploration_final_eps": 0.05, "net_arch": [64, 64]}),
    ]

    for run_id, alg, cfg in p2_runs:
        run_single_experiment(run_id, alg, "phase2_batch_gamma", cfg, timesteps=TIMESTEPS_PHASE2, seed=42)

    # Analyze combined Phase 1 and 2 to select best core parameters
    df = pd.read_csv(EXP_DIR / "evaluations" / "validation_results.csv")
    df_p12 = df[df["phase"].isin(["phase1_lr", "phase2_batch_gamma"])].copy()
    df_p12["score"] = df_p12["mean_episode_reward"] + 0.5 * df_p12["pest_reduction_pct"] + 0.3 * df_p12["agricultural_success_rate_pct"]

    best_p2_configs = {}
    for alg in ["PPO", "TRPO", "DDQN"]:
        sub = df_p12[df_p12["algorithm"] == alg].sort_values(by="score", ascending=False).iloc[0]
        # Load the configuration JSON of the winning run
        with open(EXP_DIR / "configs" / f"{sub['run_id']}.json", "r") as f:
            best_p2_configs[alg] = json.load(f)["config"]
        print(f"[{alg}] Phase 2 Best Config Selected from {sub['run_id']} (Score: {sub['score']:.2f})")

    return best_p2_configs


def run_phase3_arch_exploration(base_configs: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Phase 3: Architecture & Algorithm-Specific Dynamics."""
    print("\n#######################################################")
    print(">>> STARTING PHASE 3: ARCHITECTURE & EXPLORATION TUNING")
    print("#######################################################")

    p3_runs = [
        # PPO
        ("PPO_P3_ARCH_N", "PPO", {**base_configs["PPO"], "net_arch": [32, 32, 32]}),
        ("PPO_P3_ARCH_W", "PPO", {**base_configs["PPO"], "net_arch": [128, 128]}),
        ("PPO_P3_ENT05", "PPO", {**base_configs["PPO"], "ent_coef": 0.05}),
        ("PPO_P3_CLIP30", "PPO", {**base_configs["PPO"], "clip_range": 0.30}),
        # TRPO
        ("TRPO_P3_ARCH_N", "TRPO", {**base_configs["TRPO"], "net_arch": [32, 32, 32]}),
        ("TRPO_P3_ARCH_W", "TRPO", {**base_configs["TRPO"], "net_arch": [128, 128]}),
        ("TRPO_P3_KL03", "TRPO", {**base_configs["TRPO"], "target_kl": 0.03}),
        ("TRPO_P3_CG25", "TRPO", {**base_configs["TRPO"], "cg_max_steps": 25}),
        # DDQN
        ("DDQN_P3_ARCH_N", "DDQN", {**base_configs["DDQN"], "net_arch": [32, 32, 32]}),
        ("DDQN_P3_ARCH_W", "DDQN", {**base_configs["DDQN"], "net_arch": [128, 128]}),
        ("DDQN_P3_EPS50", "DDQN", {**base_configs["DDQN"], "exploration_fraction": 0.50}),
        ("DDQN_P3_SYNC1K", "DDQN", {**base_configs["DDQN"], "target_update_interval": 1000}),
    ]

    for run_id, alg, cfg in p3_runs:
        run_single_experiment(run_id, alg, "phase3_arch_exploration", cfg, timesteps=TIMESTEPS_PHASE3, seed=42)

    # Select overall champion config per algorithm across Phases 1, 2, and 3
    df = pd.read_csv(EXP_DIR / "evaluations" / "validation_results.csv")
    df_p123 = df[df["phase"].isin(["phase1_lr", "phase2_batch_gamma", "phase3_arch_exploration"])].copy()
    df_p123["score"] = df_p123["mean_episode_reward"] + 0.5 * df_p123["pest_reduction_pct"] + 0.3 * df_p123["agricultural_success_rate_pct"]

    champion_configs = {}
    for alg in ["PPO", "TRPO", "DDQN"]:
        sub = df_p123[df_p123["algorithm"] == alg].sort_values(by="score", ascending=False).iloc[0]
        with open(EXP_DIR / "configs" / f"{sub['run_id']}.json", "r") as f:
            champion_configs[alg] = {
                "source_run_id": sub["run_id"],
                "score": float(sub["score"]),
                "config": json.load(f)["config"]
            }
        print(f"[{alg}] CHAMPION CONFIG: {sub['run_id']} with Score {sub['score']:.2f}")

    return champion_configs


def run_phase4_multi_seed(champion_configs: Dict[str, Dict[str, Any]]):
    """Phase 4: Multi-Seed Statistical Validation."""
    print("\n#######################################################")
    print(">>> STARTING PHASE 4: MULTI-SEED VALIDATION")
    print("#######################################################")

    seeds = [42, 123, 2026]
    for alg in ["PPO", "TRPO", "DDQN"]:
        cfg = champion_configs[alg]["config"]
        for s in seeds:
            run_id = f"{alg}_CHAMPION_SEED_{s}"
            run_single_experiment(run_id, alg, "phase4_multi_seed", cfg, timesteps=TIMESTEPS_PHASE4, seed=s)


def run_phase5_final_evaluation(champion_configs: Dict[str, Dict[str, Any]]):
    """Phase 5: Exactly ONE final comparison on the held-out evaluation partition."""
    print("\n#######################################################")
    print(">>> STARTING PHASE 5: FINAL HELD-OUT EVALUATION")
    print("#######################################################")

    # 1. Evaluate Original Baselines on Held-Out Split
    print("\nEvaluating Original Baseline Checkpoints on Held-Out Split...")
    orig_models = {
        "PPO_Original_Baseline": PPO.load(str(ROOT / "models" / "agrirl_ppo_improved.zip"), device="cpu"),
        "TRPO_Original_Baseline": TRPO.load(str(ROOT / "trpo_experiment" / "models" / "agrirl_trpo.zip"), device="cpu"),
        "DDQN_Original_Baseline": DoubleDQN.load(str(ROOT / "ddqn_experiment" / "models" / "agrirl_ddqn.zip"), device="cpu"),
    }

    final_records = []
    for name, model in orig_models.items():
        alg = name.split("_")[0]
        metrics = evaluate_policy(model, split="eval", episodes=10, seed_start=515)
        final_records.append({
            "model_type": "Original Baseline",
            "algorithm": alg,
            "run_id": name,
            **metrics
        })

    # 2. Evaluate Selected Champion Models (seed 42 checkpoints) on Held-Out Split
    print("\nEvaluating Optimized Champion Checkpoints on Held-Out Split...")
    for alg in ["PPO", "TRPO", "DDQN"]:
        champ_run_id = f"{alg}_CHAMPION_SEED_42"
        ckpt_path = EXP_DIR / "checkpoints" / f"{champ_run_id}.zip"
        if alg == "PPO":
            model = PPO.load(str(ckpt_path), device="cpu")
        elif alg == "TRPO":
            model = TRPO.load(str(ckpt_path), device="cpu")
        elif alg == "DDQN":
            model = DoubleDQN.load(str(ckpt_path), device="cpu")

        metrics = evaluate_policy(model, split="eval", episodes=10, seed_start=515)
        final_records.append({
            "model_type": "Optimized Champion",
            "algorithm": alg,
            "run_id": champ_run_id,
            **metrics
        })

    df_final = pd.DataFrame(final_records)
    out_path = EXP_DIR / "evaluations" / "final_heldout_comparison.csv"
    df_final.to_csv(out_path, index=False)
    print(f"\nFinal held-out evaluation saved to: {out_path}")
    print(df_final[["model_type", "algorithm", "mean_episode_reward", "agricultural_success_rate_pct", "pest_reduction_pct", "crop_health_improvement_pct"]].to_string(index=False))


if __name__ == "__main__":
    t_start = time.time()
    best_lrs = run_phase1_learning_rates()
    best_p2 = run_phase2_batch_gamma(best_lrs)
    champions = run_phase3_arch_exploration(best_p2)
    run_phase4_multi_seed(champions)
    run_phase5_final_evaluation(champions)
    elapsed = time.time() - t_start
    print(f"\n=======================================================")
    print(f"ALL 5 PHASES COMPLETED IN {elapsed/60:.2f} MINUTES!")
    print(f"=======================================================")
