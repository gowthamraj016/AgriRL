"""Visualize one trained-policy agricultural simulation episode."""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.colors import LinearSegmentedColormap
from stable_baselines3 import PPO, SAC

from agrirl_env import AgGymEnv
from sac_experiment.sac_discrete_adapter import DiscreteTreatmentActionWrapper


def resolve_model_path(path: str, algorithm: str = "PPO") -> str:
    candidates = [path]
    if algorithm == "PPO":
        candidates.extend(
            [
                os.path.join("models", "agrirl_ppo_improved.zip"),
                os.path.join("AgriRL", "models", "agrirl_ppo_improved.zip"),
            ]
        )
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(f"Could not locate the trained {algorithm} model.")


def run_visual_simulation(
    model_path: str, seed: int, interval: int, algorithm: str = "PPO"
) -> None:
    env = AgGymEnv(mode="eval", seed=seed, max_episode_steps=25)
    if algorithm == "SAC":
        model = SAC.load(
            resolve_model_path(model_path, algorithm),
            env=DiscreteTreatmentActionWrapper(env),
            device="cpu",
        )
    else:
        model = PPO.load(resolve_model_path(model_path, algorithm), device="cpu")
    observation, info = env.reset(seed=seed)

    rng = np.random.default_rng(seed)
    field_shape = (12, 20)
    field_noise = rng.normal(0.0, 0.08, field_shape)
    pest_cmap = LinearSegmentedColormap.from_list(
        "pest_severity", ["#2e7d32", "#f9a825", "#c62828"]
    )

    figure, axis = plt.subplots(figsize=(11, 7))
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_title("AgriRL Virtual Field Simulation", fontsize=16, fontweight="bold")
    image = axis.imshow(np.zeros(field_shape), cmap=pest_cmap, vmin=0.0, vmax=1.0)
    colorbar = figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    colorbar.set_label("Pest severity")
    status = figure.text(0.02, 0.02, "", fontsize=11, family="monospace")

    state = {"observation": observation, "info": info, "step": 0, "reward": 0.0}

    def update(_frame: int):
        if state["step"] >= env.max_episode_steps:
            return image, status

        action, _ = model.predict(state["observation"], deterministic=True)
        action = int(np.argmax(np.asarray(action))) if algorithm == "SAC" else int(action)
        state["observation"], reward, terminated, truncated, step_info = env.step(action)
        state["step"] += 1
        state["reward"] += reward

        pest_level = step_info["pest_damage_next"] / 100.0
        health_level = step_info["crop_health_next"] / 100.0
        field = np.clip(pest_level + field_noise * (0.35 + 0.65 * pest_level), 0.0, 1.0)
        field *= 0.65 + 0.35 * (1.0 - health_level)
        image.set_data(field)
        status.set_text(
            f"Step: {state['step']:02d}/25   Action: {step_info['action_name']:<16} "
            f"Reward: {reward:+6.2f}   Episode return: {state['reward']:+7.2f}\n"
            f"Pest damage: {step_info['pest_damage_next']:6.2f}%   "
            f"Crop health: {step_info['crop_health_next']:6.2f}%   "
            f"Efficacy: {step_info['efficacy'] * 100:5.1f}%"
        )
        axis.set_title(
            f"AgriRL Virtual Field Simulation | {step_info['action_name']}",
            fontsize=16,
            fontweight="bold",
        )

        if terminated or truncated:
            animation.event_source.stop()
        return image, status

    animation = FuncAnimation(
        figure,
        update,
        frames=env.max_episode_steps,
        interval=interval,
        blit=False,
        repeat=False,
    )
    plt.tight_layout(rect=(0, 0.08, 1, 1))
    plt.show()
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Display one AgriRL virtual field episode.")
    parser.add_argument(
        "--model", help="Model path (defaults to the selected algorithm's checkpoint)"
    )
    parser.add_argument("--algorithm", choices=("PPO", "SAC"), default="PPO")
    parser.add_argument("--seed", type=int, default=10001, help="Simulation seed")
    parser.add_argument("--interval", type=int, default=700, help="Milliseconds per step")
    args = parser.parse_args()
    model_path = args.model or (
        "models/agrirl_ppo_improved.zip"
        if args.algorithm == "PPO"
        else os.path.join("sac_experiment", "models", "agrirl_sac.zip")
    )
    run_visual_simulation(model_path, args.seed, args.interval, args.algorithm)