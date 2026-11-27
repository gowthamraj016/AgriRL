"""
AgriRL: Adaptive Pest Management via Vision-Inspired Reinforcement Learning
Demonstration Module: Real-Time Agricultural Decision Support & Adaptive Scenarios

This script loads a trained AgriRL policy and provides:
1. Interactive decision inference on any target agricultural state.
2. PPO action probabilities or SAC's relative actor preferences.
3. Demonstration across 5 distinct adaptive agricultural scenarios:
   - Scenario 1: Very low pest damage + healthy crop
   - Scenario 2: Low pest damage + healthy crop
   - Scenario 3: Moderate pest damage + moderate crop stress
   - Scenario 4: High pest damage + poor crop health
   - Scenario 5: Very high pest damage + severe crop stress
4. Explicit state transition display:
   State -> Policy Action -> Treatment Recommendation -> Reward -> Next State.

NOTE: All recommendations are inferred strictly from trained neural network logits.
NO hard-coded if-else decision rules are used.
"""

import os
import argparse
import numpy as np
import torch
from stable_baselines3 import PPO, SAC
from agrirl_env import AgGymEnv
from sac_experiment.sac_discrete_adapter import DiscreteTreatmentActionWrapper


def resolve_model_path(
    path: str = "models/agrirl_ppo_improved.zip",
    algorithm: str = "PPO",
) -> str:
    candidates = [
        path,
        os.path.join("AgriRL", path),
        os.path.join("..", path),
    ]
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
    raise FileNotFoundError(f"Could not locate trained model at {path}. Please train first via train_ppo.py.")


def predict_treatment_with_probabilities(
    model,
    algorithm: str = "PPO",
    pest_damage: float = 45.0,
    crop_health: float = 65.0,
    crop_stress: float = 35.0,
    temperature: float = 30.0,
    humidity: float = 70.0,
    soil_moisture: float = 55.0,
    ndvi: float = 0.60,
    crop_growth_stage: int = 2,
    pest_hotspots: int = 0
):
    """Encode a state and return the selected treatment and policy scores."""
    obs = np.array([
        pest_damage / 100.0,
        crop_health / 100.0,
        crop_stress / 100.0,
        temperature / 50.0,
        humidity / 100.0,
        soil_moisture / 100.0,
        np.clip(ndvi, 0.0, 1.0),
        (crop_growth_stage - 1.0) / 3.0,
        float(pest_hotspots)
    ], dtype=np.float32)

    # SAC emits a continuous vector; the adapter's argmax selects a treatment.
    raw_action, _ = model.predict(obs, deterministic=True)
    if algorithm == "SAC":
        scores = np.asarray(raw_action, dtype=np.float32).reshape(-1)
        action = int(np.argmax(scores))
        preference = np.exp(scores - scores.max())
        probs = preference / preference.sum()
    else:
        action = int(raw_action)
        obs_tensor = torch.as_tensor(obs.reshape(1, -1), dtype=torch.float32)
        with torch.no_grad():
            dist = model.policy.get_distribution(obs_tensor)
            probs = dist.distribution.probs.cpu().numpy()[0]

    action_name = AgGymEnv.ACTION_NAMES[action]
    return action, action_name, probs, obs


def run_single_step_simulation(env: AgGymEnv, state_dict: dict, action: int):
    """Applies action to environment and returns step reward and next state."""
    env.reset(options={"initial_state": state_dict})
    obs, reward, terminated, truncated, info = env.step(action)
    next_state = {
        "pest_damage": info["pest_damage_next"],
        "crop_health": info["crop_health_next"],
        "crop_stress": 100.0 - info["crop_health_next"]
    }
    return reward, next_state, info


def run_demonstration(custom_args=None):
    algorithm = getattr(custom_args, "algorithm", "PPO").upper()
    model_path = resolve_model_path(
        "models/agrirl_ppo_improved.zip"
        if algorithm == "PPO"
        else os.path.join("sac_experiment", "models", "agrirl_sac.zip"),
        algorithm=algorithm,
    )
    env = AgGymEnv(seed=42)
    if algorithm == "SAC":
        model = SAC.load(
            model_path,
            env=DiscreteTreatmentActionWrapper(env),
            device="cpu",
        )
    else:
        model = PPO.load(model_path, device="cpu")

    # Default Target State
    pest = custom_args.pest if custom_args and custom_args.pest is not None else 45.0
    health = custom_args.health if custom_args and custom_args.health is not None else 65.0
    stress = custom_args.stress if custom_args and custom_args.stress is not None else (100.0 - health)
    temp = custom_args.temp if custom_args and custom_args.temp is not None else 30.0
    hum = custom_args.humidity if custom_args and custom_args.humidity is not None else 70.0
    moisture = custom_args.moisture if custom_args and custom_args.moisture is not None else 55.0
    ndvi = custom_args.ndvi if custom_args and custom_args.ndvi is not None else 0.60

    action, action_name, probs, obs = predict_treatment_with_probabilities(
        model=model,
        algorithm=algorithm,
        pest_damage=pest,
        crop_health=health,
        crop_stress=stress,
        temperature=temp,
        humidity=hum,
        soil_moisture=moisture,
        ndvi=ndvi
    )

    state_input = {
        "pest_damage": pest,
        "crop_health": health,
        "crop_stress": stress,
        "temperature": temp,
        "humidity": hum,
        "soil_moisture": moisture,
        "ndvi": ndvi,
        "crop_growth_stage": 2,
        "pest_hotspots": 0
    }
    reward, next_state, info = run_single_step_simulation(env, state_input, action)

    # Print Formatted Decision Box as specified
    print("\n--------------------------------")
    print(f"AgriRL {algorithm} Decision")
    print("--------------------------------")
    print(f"Pest Damage: {pest:.1f}%")
    print(f"Crop Health: {health:.1f}%")
    print(f"Temperature: {temp:.1f}°C | Humidity: {hum:.1f}% | Soil Moisture: {moisture:.1f}% | NDVI: {ndvi:.2f}")
    print(f"\nRecommended Treatment: {action_name}")
    print(f"\nAction: {action}")
    score_label = (
        "Normalized actor preference (not calibrated probabilities)"
        if algorithm == "SAC"
        else "Action probabilities"
    )
    print(f"\n{score_label} ({algorithm} policy):")
    for idx, (name, p) in enumerate(zip(AgGymEnv.ACTION_NAMES.values(), probs)):
        star = " <-- SELECTED" if idx == action else ""
        print(f"  {name:16s}: {p * 100:5.1f}%{star}")
    print("--------------------------------")
    print(f"Simulated Immediate Step Reward: {reward:+.3f}")
    print(f"Projected Next Pest Damage:      {next_state['pest_damage']:.1f}% (Drop: {pest - next_state['pest_damage']:.1f}%)")
    print(f"Projected Next Crop Health:      {next_state['crop_health']:.1f}%")
    print("--------------------------------\n")

    # 5 Adaptive Scenarios Validation
    print("=" * 80)
    print(f" {algorithm} ADAPTIVE BEHAVIOR VALIDATION ACROSS 5 DIVERSE SCENARIOS")
    print("=" * 80)

    scenarios = [
        {
            "name": "Scenario 1: Very Low Pest Damage + Healthy Crop",
            "state": {"pest_damage": 8.0, "crop_health": 92.0, "crop_stress": 8.0, "temperature": 24.0, "humidity": 50.0, "soil_moisture": 25.0, "ndvi": 0.82}
        },
        {
            "name": "Scenario 2: Low Pest Damage + Healthy Crop",
            "state": {"pest_damage": 22.0, "crop_health": 80.0, "crop_stress": 20.0, "temperature": 26.0, "humidity": 58.0, "soil_moisture": 22.0, "ndvi": 0.73}
        },
        {
            "name": "Scenario 3: Moderate Pest Damage + Moderate Crop Stress",
            "state": {"pest_damage": 45.0, "crop_health": 65.0, "crop_stress": 35.0, "temperature": 30.0, "humidity": 70.0, "soil_moisture": 55.0, "ndvi": 0.60}
        },
        {
            "name": "Scenario 4: High Pest Damage + Poor Crop Health",
            "state": {"pest_damage": 68.0, "crop_health": 45.0, "crop_stress": 55.0, "temperature": 32.0, "humidity": 76.0, "soil_moisture": 20.0, "ndvi": 0.44}
        },
        {
            "name": "Scenario 5: Very High Pest Damage + Severe Crop Stress",
            "state": {"pest_damage": 88.0, "crop_health": 25.0, "crop_stress": 75.0, "temperature": 34.0, "humidity": 82.0, "soil_moisture": 15.0, "ndvi": 0.30}
        }
    ]

    for sc in scenarios:
        st = sc["state"]
        act, act_name, p_dist, _ = predict_treatment_with_probabilities(
            model=model,
            algorithm=algorithm,
            pest_damage=st["pest_damage"],
            crop_health=st["crop_health"],
            crop_stress=st["crop_stress"],
            temperature=st["temperature"],
            humidity=st["humidity"],
            soil_moisture=st["soil_moisture"],
            ndvi=st["ndvi"]
        )
        rew, nxt, _ = run_single_step_simulation(env, st, act)

        print(f"\n{sc['name']}")
        print(f"  Current State:  Pest={st['pest_damage']:.1f}%, Health={st['crop_health']:.1f}%, Stress={st['crop_stress']:.1f}%")
        print(f"  {algorithm} Action:    {act} -> Treatment: {act_name}")
        probs_str = " | ".join([f"{n.split()[0]}: {p*100:.0f}%" for n, p in zip(AgGymEnv.ACTION_NAMES.values(), p_dist)])
        print(f"  Policy Scores:  [{probs_str}]")
        print(f"  Step Reward:    {rew:+.2f}")
        print(f"  Next State:     Pest={nxt['pest_damage']:.1f}%, Health={nxt['crop_health']:.1f}% (Net Pest Reduction: {st['pest_damage'] - nxt['pest_damage']:+.1f}%)")

    print("\n" + "=" * 80)
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AgriRL policy demonstration")
    parser.add_argument("--algorithm", choices=("PPO", "SAC"), default="PPO")
    parser.add_argument("--pest", type=float, default=None, help="Pest Damage percentage (e.g. 45.0)")
    parser.add_argument("--health", type=float, default=None, help="Crop Health percentage (e.g. 65.0)")
    parser.add_argument("--stress", type=float, default=None, help="Crop Stress percentage (e.g. 35.0)")
    parser.add_argument("--temp", type=float, default=None, help="Temperature in Celsius (e.g. 30.0)")
    parser.add_argument("--humidity", type=float, default=None, help="Humidity percentage (e.g. 70.0)")
    parser.add_argument("--moisture", type=float, default=None, help="Soil Moisture percentage (e.g. 55.0)")
    parser.add_argument("--ndvi", type=float, default=None, help="NDVI (e.g. 0.60)")
    args = parser.parse_args()

    run_demonstration(args)
