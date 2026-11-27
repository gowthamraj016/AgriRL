"""Train a Soft Actor-Critic policy for AgriRL treatment decisions."""

import json
import argparse
import random
import sys
import time
from pathlib import Path

EXPERIMENT_DIR = Path(__file__).resolve().parent
ROOT = EXPERIMENT_DIR.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EXPERIMENT_DIR))

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from agrirl_env import AgGymEnv
from sac_discrete_adapter import DiscreteTreatmentActionWrapper

MODEL_PATH = EXPERIMENT_DIR / "models" / "agrirl_sac.zip"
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
                self.records.append(
                    {
                        "timestep": self.num_timesteps,
                        "episode": self.episode_count,
                        "reward": float(info["episode"]["r"]),
                        "length": int(info["episode"]["l"]),
                    }
                )
        return True

    def _on_training_end(self) -> None:
        if not self.records:
            return
        frame = pd.DataFrame(self.records)
        frame["reward_moving_avg"] = frame["reward"].rolling(
            window=25, min_periods=1
        ).mean()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(self.log_path, index=False)
        print(f"Saved {len(frame)} episode records to {self.log_path}")


def train(
    total_timesteps: int = 60_000,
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
    env = Monitor(DiscreteTreatmentActionWrapper(train_env))
    hyperparameters = {
        "learning_rate": 3e-4,
        "buffer_size": 50_000,
        "learning_starts": 500,
        "batch_size": 64,
        "tau": 0.005,
        "gamma": 0.99,
        "train_freq": 1,
        "gradient_steps": 1,
    }

    model = SAC(
        policy="MlpPolicy",
        env=env,
        **hyperparameters,
        policy_kwargs={"net_arch": [64, 64]},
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
        "algorithm": "SAC (Soft Actor-Critic)",
        "total_timesteps": total_timesteps,
        "seed": seed,
        "elapsed_seconds": round(elapsed_seconds, 2),
        "episodes_completed": callback.episode_count,
        "policy_architecture": "MlpPolicy (64x64 actor and critics)",
        "observation_dim": int(train_env.observation_space.shape[0]),
        "action_dim": int(train_env.action_space.n),
        "actions": AgGymEnv.ACTION_NAMES,
        "action_adapter": "argmax of SAC's continuous four-value action",
        "hyperparameters": hyperparameters,
        "model_file": str(model_path),
        "log_file": str(log_path),
    }
    summary_path.write_text(json.dumps(summary, indent=4), encoding="utf-8")
    env.close()
    print(f"SAC model saved to {model_path}")
    print(f"Training summary saved to {summary_path}")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=60_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--log-path", type=Path, default=LOG_PATH)
    parser.add_argument("--summary-path", type=Path, default=SUMMARY_PATH)
    args = parser.parse_args()
    train(
        total_timesteps=args.timesteps,
        seed=args.seed,
        model_path=args.model_path,
        log_path=args.log_path,
        summary_path=args.summary_path,
    )
