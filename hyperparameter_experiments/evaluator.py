"""Standardized policy evaluation harness for validation and held-out evaluation."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from data_split import create_partitioned_env


def evaluate_policy(
    model: Any,
    split: str = "val",
    episodes: int = 10,
    seed_start: int = 515,
) -> Dict[str, Any]:
    """
    Evaluates a trained policy deterministically across matched episodes on the specified split.
    Uses identical criteria as the official AgriRL benchmark.
    """
    env = create_partitioned_env(split=split, seed=seed_start)

    rewards: List[float] = []
    initial_pests: List[float] = []
    final_pests: List[float] = []
    initial_healths: List[float] = []
    final_healths: List[float] = []
    ag_successes: List[int] = []
    treatment_costs: List[float] = []
    excessive_penalties: List[float] = []
    action_counts = {0: 0, 1: 0, 2: 0, 3: 0}
    total_steps = 0

    for ep in range(episodes):
        obs, info = env.reset(seed=seed_start + ep)
        init_pest = float(info["pest_damage"])
        init_health = float(info["crop_health"])
        ep_reward = 0.0
        ep_cost = 0.0
        ep_excessive = 0.0
        done = False
        step = 0

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            action = int(action)
            action_counts[action] = action_counts.get(action, 0) + 1
            obs, r, term, trunc, step_info = env.step(action)
            
            ep_reward += float(r)
            ep_cost += float(step_info.get("treatment_cost", 0.0))
            ep_excessive += float(step_info.get("excessive_penalty", 0.0))
            step += 1
            total_steps += 1
            done = term or trunc

        final_pest = float(step_info["pest_damage_next"])
        final_health = float(step_info["crop_health_next"])
        
        # Strict Agricultural Success criterion: 25 steps & pest <= 20% & health >= 50%
        success = (step == 25 and final_pest <= 20.0 and final_health >= 50.0)

        rewards.append(ep_reward)
        initial_pests.append(init_pest)
        final_pests.append(final_pest)
        initial_healths.append(init_health)
        final_healths.append(final_health)
        ag_successes.append(1 if success else 0)
        treatment_costs.append(ep_cost)
        excessive_penalties.append(ep_excessive)

    # Compute aggregate metrics
    mean_reward = float(np.mean(rewards))
    reward_std = float(np.std(rewards))
    mean_init_pest = float(np.mean(initial_pests))
    mean_final_pest = float(np.mean(final_pests))
    pest_red_pct = float((mean_init_pest - mean_final_pest) / max(0.01, mean_init_pest) * 100.0)

    mean_init_health = float(np.mean(initial_healths))
    mean_final_health = float(np.mean(final_healths))
    health_imp_pct = float((mean_final_health - mean_init_health) / max(0.01, mean_init_health) * 100.0)

    ag_success_rate = float(np.mean(ag_successes) * 100.0)
    treatment_cost_per_ep = float(np.mean(treatment_costs))
    
    # Excessive treatment rate (% of episodes with positive excessive treatment penalty)
    excessive_rate = float(np.mean([1 if p > 0.0 else 0 for p in excessive_penalties]) * 100.0)

    # Treatment distribution
    act_0_pct = float(action_counts[0] / max(1, total_steps) * 100.0)
    act_1_pct = float(action_counts[1] / max(1, total_steps) * 100.0)
    act_2_pct = float(action_counts[2] / max(1, total_steps) * 100.0)
    act_3_pct = float(action_counts[3] / max(1, total_steps) * 100.0)

    # Benchmark inference latency over 500 forward passes
    dummy_obs = np.random.uniform(0.0, 1.0, size=(9,)).astype(np.float32)
    latencies = []
    # Warmup
    for _ in range(50):
        _ = model.predict(dummy_obs, deterministic=True)
    for _ in range(500):
        t0 = time.perf_counter()
        _ = model.predict(dummy_obs, deterministic=True)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    latency_mean = float(np.mean(latencies))
    latency_p95 = float(np.percentile(latencies, 95))

    return {
        "split": split,
        "episodes": episodes,
        "mean_episode_reward": round(mean_reward, 2),
        "reward_std": round(reward_std, 2),
        "mean_final_pest_damage_pct": round(mean_final_pest, 2),
        "pest_reduction_pct": round(pest_red_pct, 2),
        "mean_final_crop_health_pct": round(mean_final_health, 2),
        "crop_health_improvement_pct": round(health_imp_pct, 2),
        "agricultural_success_rate_pct": round(ag_success_rate, 1),
        "treatment_pct_none": round(act_0_pct, 1),
        "treatment_pct_low": round(act_1_pct, 1),
        "treatment_pct_med": round(act_2_pct, 1),
        "treatment_pct_high": round(act_3_pct, 1),
        "treatment_cost_per_episode": round(treatment_cost_per_ep, 2),
        "excessive_treatment_rate_pct": round(excessive_rate, 1),
        "inference_latency_mean_ms": round(latency_mean, 4),
        "inference_latency_p95_ms": round(latency_p95, 4),
    }
