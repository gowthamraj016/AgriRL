"""Train a Double DQN agent without changing existing experiment artifacts."""

import json
import random
import time
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch as th
import torch.nn.functional as F
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from agrirl_env import AgGymEnv

MODEL_PATH = EXPERIMENT_DIR / "models" / "agrirl_ddqn.zip"
LOG_PATH = EXPERIMENT_DIR / "logs" / "training_log.csv"
SUMMARY_PATH = EXPERIMENT_DIR / "results" / "training_summary.json"


class DoubleDQN(DQN):
    """DQN with online-network action selection and target-network evaluation."""

    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)

        losses = []
        for _ in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            discounts = getattr(replay_data, "discounts", None)
            if discounts is None:
                discounts = self.gamma

            with th.no_grad():
                next_actions = self.q_net(replay_data.next_observations).argmax(dim=1, keepdim=True)
                next_q_values = self.q_net_target(replay_data.next_observations)
                next_q_values = th.gather(next_q_values, dim=1, index=next_actions)
                target_q_values = replay_data.rewards + (1 - replay_data.dones) * discounts * next_q_values

            current_q_values = self.q_net(replay_data.observations)
            current_q_values = th.gather(current_q_values, dim=1, index=replay_data.actions.long())
            loss = F.smooth_l1_loss(current_q_values, target_q_values)
            losses.append(loss.item())

            self.policy.optimizer.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()

        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/loss", np.mean(losses))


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
    th.manual_seed(seed)
    if th.cuda.is_available():
        th.cuda.manual_seed_all(seed)

    train_env = AgGymEnv(
        dataset_path=str(ROOT / "agriculture_dataset.csv"),
        mode="train",
        seed=seed,
    )
    env = Monitor(train_env)
    hyperparameters = {
        "learning_rate": 1e-3,
        "buffer_size": 50000,
        "learning_starts": 1000,
        "batch_size": 64,
        "tau": 1.0,
        "gamma": 0.99,
        "train_freq": 4,
        "gradient_steps": 1,
        "target_update_interval": 500,
        "exploration_fraction": 0.3,
        "exploration_final_eps": 0.05,
    }
    model = DoubleDQN(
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
        "algorithm": "DDQN (Double Deep Q-Network)",
        "total_timesteps": total_timesteps,
        "seed": seed,
        "elapsed_seconds": round(elapsed_seconds, 2),
        "episodes_completed": callback.episode_count,
        "policy_architecture": "MlpPolicy (64x64 Q-network)",
        "observation_dim": int(train_env.observation_space.shape[0]),
        "action_dim": int(train_env.action_space.n),
        "actions": AgGymEnv.ACTION_NAMES,
        "hyperparameters": hyperparameters,
        "model_file": str(model_path.relative_to(ROOT)),
        "log_file": str(log_path.relative_to(ROOT)),
    }
    summary_path.write_text(json.dumps(summary, indent=4), encoding="utf-8")
    env.close()
    print(f"DDQN model saved to {model_path}")
    print(f"Training summary saved to {summary_path}")
    return model


if __name__ == "__main__":
    train()
