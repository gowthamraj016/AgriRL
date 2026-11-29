"""Unified experiment execution engine with exact manifest saving and artifact logging."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict

import pandas as pd
from stable_baselines3 import PPO
from sb3_contrib import TRPO

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ddqn_experiment.train_ddqn import DoubleDQN
from data_split import create_partitioned_env
from logger_callback import ExperimentLoggerCallback
from evaluator import evaluate_policy

EXP_DIR = ROOT / "hyperparameter_experiments"
CONFIGS_DIR = EXP_DIR / "configs"
CHECKPOINTS_DIR = EXP_DIR / "checkpoints"
LOGS_DIR = EXP_DIR / "logs"
EVALS_DIR = EXP_DIR / "evaluations"

for d in (CONFIGS_DIR, CHECKPOINTS_DIR, LOGS_DIR, EVALS_DIR):
    d.mkdir(parents=True, exist_ok=True)


def build_model(algorithm: str, env: Any, config: Dict[str, Any], seed: int) -> Any:
    """Builds the RL agent strictly from the specified configuration."""
    alg = algorithm.upper()
    net_arch = config.get("net_arch", [64, 64])

    if alg == "PPO":
        policy_kwargs = {"net_arch": dict(pi=net_arch, vf=net_arch)}
        return PPO(
            policy="MlpPolicy",
            env=env,
            learning_rate=config["learning_rate"],
            n_steps=config.get("n_steps", 512),
            batch_size=config.get("batch_size", 64),
            n_epochs=config.get("n_epochs", 10),
            gamma=config.get("gamma", 0.99),
            gae_lambda=config.get("gae_lambda", 0.95),
            clip_range=config.get("clip_range", 0.20),
            ent_coef=config.get("ent_coef", 0.02),
            policy_kwargs=policy_kwargs,
            verbose=0,
            seed=seed,
            device="cpu",
        )
    elif alg == "TRPO":
        policy_kwargs = {"net_arch": dict(pi=net_arch, vf=net_arch)}
        return TRPO(
            policy="MlpPolicy",
            env=env,
            learning_rate=config["learning_rate"],
            n_steps=config.get("n_steps", 1024),
            batch_size=config.get("batch_size", 128),
            gamma=config.get("gamma", 0.99),
            gae_lambda=config.get("gae_lambda", 0.95),
            target_kl=config.get("target_kl", 0.01),
            cg_max_steps=config.get("cg_max_steps", 15),
            n_critic_updates=config.get("n_critic_updates", 10),
            policy_kwargs=policy_kwargs,
            verbose=0,
            seed=seed,
            device="cpu",
        )
    elif alg == "DDQN":
        policy_kwargs = {"net_arch": net_arch}
        return DoubleDQN(
            policy="MlpPolicy",
            env=env,
            learning_rate=config["learning_rate"],
            buffer_size=config.get("buffer_size", 50000),
            learning_starts=config.get("learning_starts", 1000),
            batch_size=config.get("batch_size", 64),
            tau=config.get("tau", 1.0),
            gamma=config.get("gamma", 0.99),
            train_freq=config.get("train_freq", 4),
            gradient_steps=config.get("gradient_steps", 1),
            target_update_interval=config.get("target_update_interval", 500),
            exploration_fraction=config.get("exploration_fraction", 0.30),
            exploration_final_eps=config.get("exploration_final_eps", 0.05),
            policy_kwargs=policy_kwargs,
            verbose=0,
            seed=seed,
            device="cpu",
        )
    else:
        raise ValueError(f"Unsupported algorithm {algorithm}")


def run_single_experiment(
    run_id: str,
    algorithm: str,
    phase: str,
    config: Dict[str, Any],
    timesteps: int,
    seed: int = 42,
    eval_split: str = "val",
) -> Dict[str, Any]:
    """
    Executes a single controlled experiment run:
    1. Saves configuration manifest to JSON.
    2. Trains agent on train_inner split.
    3. Logs training diagnostics.
    4. Evaluates on validation split.
    5. Saves checkpoint.
    6. Appends to validation_results.csv.
    """
    print(f"\n=======================================================")
    print(f"[{algorithm}] Running {run_id} (Phase: {phase}, Steps: {timesteps}, Seed: {seed})")
    print(f"Config: {config}")
    print(f"=======================================================")

    # 1. Save configuration manifest
    manifest_path = CONFIGS_DIR / f"{run_id}.json"
    manifest = {
        "run_id": run_id,
        "algorithm": algorithm,
        "phase": phase,
        "timesteps": timesteps,
        "seed": seed,
        "eval_split": eval_split,
        "config": config,
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    # 2. Setup training environment and callback
    train_env = create_partitioned_env(split="train_inner", seed=seed)
    log_path = LOGS_DIR / f"{run_id}_training_log.csv"
    callback = ExperimentLoggerCallback(algorithm=algorithm, log_path=log_path)

    # 3. Build model and train
    model = build_model(algorithm, train_env, config, seed)
    t0 = time.time()
    model.learn(total_timesteps=timesteps, callback=callback)
    training_time = round(time.time() - t0, 2)
    print(f"Training completed in {training_time}s")

    # 4. Save checkpoint
    checkpoint_path = CHECKPOINTS_DIR / f"{run_id}.zip"
    model.save(str(checkpoint_path))

    # 5. Run evaluation on validation partition
    eval_metrics = evaluate_policy(model, split=eval_split, episodes=10, seed_start=515)
    print(f"Validation Result -> Reward: {eval_metrics['mean_episode_reward']} | Success: {eval_metrics['agricultural_success_rate_pct']}% | Pest Red: {eval_metrics['pest_reduction_pct']}%")

    # 6. Assemble record
    record = {
        "run_id": run_id,
        "algorithm": algorithm,
        "phase": phase,
        "timesteps": timesteps,
        "seed": seed,
        "training_time_seconds": training_time,
        **{f"param_{k}": str(v) for k, v in config.items()},
        **eval_metrics,
    }

    # 7. Update evaluations CSV
    csv_path = EVALS_DIR / "validation_results.csv"
    df_new = pd.DataFrame([record])
    if csv_path.exists():
        df_old = pd.read_csv(csv_path)
        # Avoid duplicate run_ids
        df_old = df_old[df_old["run_id"] != run_id]
        df_all = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df_all = df_new
    df_all.to_csv(csv_path, index=False)

    return record
