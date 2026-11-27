"""
AgriRL: Adaptive Pest Management via Vision-Inspired Reinforcement Learning
Training Module: PPO Agent Retraining on Sequential AgGym Environment

This script retrains the Proximal Policy Optimization (PPO) agent on the updated
sequential AgGym environment with state-dependent efficacy and improved multi-objective rewards.

Key Features:
- Sequential 25-step growing season episodes.
- State-dependent treatment efficacy.
- Balanced exploration via tuned entropy coefficient (ent_coef=0.02).
- Saves trained model to models/agrirl_ppo_improved.zip.
- Saves step-by-step training rewards to logs/training_log.csv.
"""

import os
import json
import time
import random
import numpy as np
import pandas as pd
import torch
import gymnasium as gym

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback

from agrirl_env import AgGymEnv


class TrainingLoggerCallback(BaseCallback):
    """
    Callback for tracking episode returns, lengths, and convergence metrics.
    """
    def __init__(self, log_path: str = "logs/training_log.csv", verbose: int = 1):
        super().__init__(verbose)
        self.log_path = log_path
        self.records = []
        self.episode_count = 0

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self.episode_count += 1
                ep_reward = info["episode"]["r"]
                ep_length = info["episode"]["l"]
                self.records.append({
                    "timestep": self.num_timesteps,
                    "episode": self.episode_count,
                    "reward": float(ep_reward),
                    "length": int(ep_length),
                })
        return True

    def _on_training_end(self) -> None:
        if self.records:
            df = pd.DataFrame(self.records)
            df["reward_moving_avg"] = df["reward"].rolling(window=25, min_periods=1).mean()
            os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
            df.to_csv(self.log_path, index=False)
            if self.verbose > 0:
                print(f"[Logger] Successfully saved {len(df)} episode records to {self.log_path}")


def set_seed(seed: int = 42):
    """Sets deterministic seeds across Python, NumPy, PyTorch, and Gymnasium."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train(
    total_timesteps: int = 60000,
    seed: int = 42,
    model_save_path: str = "models/agrirl_ppo_improved.zip",
    log_csv_path: str = "logs/training_log.csv",
    summary_json_path: str = "results/training_summary.json",
):
    print("=" * 75)
    print(" AgriRL: PPO Retraining on Sequential AgGym Environment")
    print("=" * 75)
    print(f"Algorithm:             Proximal Policy Optimization (PPO)")
    print(f"Total Timesteps:       {total_timesteps:,}")
    print(f"Episode Length:        25 steps per agricultural season")
    print(f"Reproducible Seed:     {seed}")
    print(f"Model Save Path:       {model_save_path}")
    print(f"Log Save Path:         {log_csv_path}")
    print("-" * 75)

    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    os.makedirs(os.path.dirname(log_csv_path), exist_ok=True)
    set_seed(seed)

    # Instantiate training environment with train split
    train_env = AgGymEnv(mode="train", seed=seed)
    env = Monitor(train_env)

    # Configure PPO Hyperparameters:
    # - MlpPolicy (64x64): Compact, fast, stable, and transparent.
    # - learning_rate=3e-4: Standard Adam step size for stable policy descent.
    # - n_steps=512, batch_size=64: Collects 512 env transitions (~20 episodes) before each update.
    # - n_epochs=10: Optimizes surrogate loss on mini-batches with stability.
    # - gamma=0.99: Long-term horizon discount (vital for sequential 25-step episodes).
    # - gae_lambda=0.95: Smooth advantage estimation balancing bias and variance.
    # - clip_range=0.20: Standard PPO clipping preventing destructive policy steps.
    # - ent_coef=0.02: Increased entropy regularization ensures thorough exploration of all 4 actions.
    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=512,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.20,
        ent_coef=0.02,
        verbose=1,
        seed=seed,
        device="cpu"
    )

    logger_callback = TrainingLoggerCallback(log_path=log_csv_path)

    start_time = time.time()
    print("\nStarting PPO optimization across sequential episodes...")
    model.learn(total_timesteps=total_timesteps, callback=logger_callback)
    elapsed_time = time.time() - start_time
    print(f"\n[Training Complete] Elapsed time: {elapsed_time:.2f}s ({elapsed_time/60:.2f} mins)")

    # Save model weights
    model.save(model_save_path)
    print(f"[Model Saved] Improved PPO model saved to: {model_save_path}")

    # Mirror model to AgriRL/models if running from root
    if not os.path.isabs(model_save_path) and not model_save_path.startswith("AgriRL"):
        agri_model_path = os.path.join("AgriRL", model_save_path)
        os.makedirs(os.path.dirname(agri_model_path), exist_ok=True)
        model.save(agri_model_path)

    # Save training metadata
    summary = {
        "algorithm": "PPO (Proximal Policy Optimization)",
        "total_timesteps": total_timesteps,
        "seed": seed,
        "elapsed_seconds": round(elapsed_time, 2),
        "episodes_completed": logger_callback.episode_count,
        "policy_architecture": "MlpPolicy (64x64)",
        "observation_dim": int(train_env.observation_space.shape[0]),
        "action_dim": int(train_env.action_space.n),
        "actions": AgGymEnv.ACTION_NAMES,
        "treatment_costs": AgGymEnv.TREATMENT_COST,
        "hyperparameters": {
            "learning_rate": 3e-4,
            "n_steps": 512,
            "batch_size": 64,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "clip_range": 0.20,
            "ent_coef": 0.02
        },
        "model_file": model_save_path,
        "log_file": log_csv_path
    }
    os.makedirs(os.path.dirname(summary_json_path) or ".", exist_ok=True)
    with open(summary_json_path, "w") as f:
        json.dump(summary, f, indent=4)
    print(f"[Summary Saved] Training metadata saved to: {summary_json_path}")
    print("=" * 75)

    env.close()
    return model


if __name__ == "__main__":
    train(total_timesteps=60000, seed=42)
