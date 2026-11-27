"""Train an A2C agent without changing the existing PPO artifacts."""

import json
import random
import time
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import A2C
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from agrirl_env import AgGymEnv

MODEL_PATH = EXPERIMENT_DIR / "models" / "agrirl_a2c.zip"
LOG_PATH = EXPERIMENT_DIR / "logs" / "training_log.csv"
SUMMARY_PATH = EXPERIMENT_DIR / "results" / "training_summary.json"


class TrainingLoggerCallback(BaseCallback):
    def __init__(self, log_path: Path, verbose: int = 1):
        super().__init__(verbose)
        self.log_path = log_path
        self.records = []
        self.episode_count = 0

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self.episode_count += 1
                self.records.append({
                    "timestep": self.num_timesteps,
                    "episode": self.episode_count,
                    "reward": float(info["episode"]["r"]),
                    "length": int(info["episode"]["l"]),
                })
        return True

    def _on_training_end(self) -> None:
        if self.records:
            frame = pd.DataFrame(self.records)
            frame["reward_moving_avg"] = frame["reward"].rolling(window=25, min_periods=1).mean()
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(self.log_path, index=False)
            if self.verbose:
                print(f"Saved {len(frame)} episode records to {self.log_path}")


def train(
    total_timesteps: int = 60000,
    seed: int = 42,
    model_path: Path = MODEL_PATH,
    log_path: Path = LOG_PATH,
    summary_path: Path = SUMMARY_PATH,
):
    for directory in (model_path.parent, log_path.parent, summary_path.parent):
        directory.mkdir(parents=True, exist_ok=True)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    train_env = AgGymEnv(
        dataset_path=str(ROOT / "agriculture_dataset.csv"),
        mode="train",
        seed=seed,
    )
    env = Monitor(train_env)
    model = A2C(
        policy="MlpPolicy",
        env=env,
        learning_rate=7e-4,
        n_steps=5,
        gamma=0.99,
        gae_lambda=1.0,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs={"net_arch": {"pi": [64, 64], "vf": [64, 64]}},
        verbose=1,
        seed=seed,
        device="cpu",
    )

    callback = TrainingLoggerCallback(log_path)
    started = time.time()
    model.learn(total_timesteps=total_timesteps, callback=callback)
    elapsed_seconds = time.time() - started
    model.save(str(model_path))

    summary = {
        "algorithm": "A2C (Advantage Actor-Critic)",
        "total_timesteps": total_timesteps,
        "seed": seed,
        "elapsed_seconds": round(elapsed_seconds, 2),
        "episodes_completed": callback.episode_count,
        "policy_architecture": "MlpPolicy (separate 64x64 policy and value networks)",
        "observation_dim": int(train_env.observation_space.shape[0]),
        "action_dim": int(train_env.action_space.n),
        "actions": AgGymEnv.ACTION_NAMES,
        "hyperparameters": {
            "learning_rate": 7e-4,
            "n_steps": 5,
            "gamma": 0.99,
            "gae_lambda": 1.0,
            "ent_coef": 0.01,
            "vf_coef": 0.5,
            "max_grad_norm": 0.5,
        },
        "model_file": str(model_path.relative_to(ROOT)),
        "log_file": str(log_path.relative_to(ROOT)),
    }
    summary_path.write_text(json.dumps(summary, indent=4), encoding="utf-8")
    env.close()
    print(f"A2C model saved to {model_path}")
    print(f"Training summary saved to {summary_path}")
    return model


if __name__ == "__main__":
    train()