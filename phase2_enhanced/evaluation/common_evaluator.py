"""Common evaluation runner for the project's actual SB3/SB3-Contrib models."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from stable_baselines3 import A2C, DQN, PPO
from sb3_contrib import TRPO

from agrirl_env import AgGymEnv
from phase2_enhanced.config import (
    ACTION_NAMES, AGRICULTURAL_SUCCESS_THRESHOLDS, DATASET_PATH, MODEL_PATHS, OUTPUT_ROOT, TRAINING_LOG_PATHS,
    TRAINING_SUMMARY_PATHS,
)
from phase2_enhanced.evaluation.agricultural_metrics import episode_agricultural_metrics
from phase2_enhanced.evaluation.convergence_metrics import load_training_diagnostics
from phase2_enhanced.evaluation.exploration_metrics import summarize_exploration
from phase2_enhanced.evaluation.policy_metrics import summarize_inference_latency
from phase2_enhanced.evaluation.process_memory import process_memory
from phase2_enhanced.evaluation.reward_metrics import (
    discounted_return,
    moving_average_return,
    summarize_regret,
    summarize_rewards,
)
from phase2_enhanced.evaluation.value_metrics import (
    calculate_bellman_residual,
    calculate_explained_variance,
    calculate_td_error,
    estimate_action_value,
    estimate_value_prediction,
    inspect_prediction,
    monte_carlo_value_errors,
    monte_carlo_value_targets,
    summarize_diagnostics,
)

MODEL_CLASSES = {"PPO": PPO, "TRPO": TRPO, "DDQN": DQN, "A2C": A2C}
STATE_KEYS = (
    "pest_damage", "crop_health", "crop_stress", "temperature", "humidity",
    "soil_moisture", "ndvi", "crop_growth_stage", "pest_hotspots",
)


def load_agent(algorithm: str, model_path: Path | None = None) -> Any:
    name = algorithm.upper()
    if name not in MODEL_CLASSES:
        raise ValueError(f"Unsupported algorithm {algorithm!r}; choose from {', '.join(MODEL_CLASSES)}.")
    path = Path(model_path or MODEL_PATHS[name])
    if not path.is_file():
        raise FileNotFoundError(f"{name} checkpoint not found: {path}")
    model = MODEL_CLASSES[name].load(str(path), device="cpu")
    probe = np.zeros(9, dtype=np.float32)
    if tuple(model.observation_space.shape or ()) != (9,) or not model.action_space.contains(0):
        raise ValueError(f"{name} checkpoint spaces do not match AgGymEnv: {model.observation_space}, {model.action_space}")
    model.predict(probe, deterministic=True)
    return model


def _state_values(state: dict[str, float], prefix: str = "") -> dict[str, float]:
    return {f"{prefix}{key}": float(state[key]) for key in STATE_KEYS}


def evaluate_algorithm(
    algorithm: str,
    episodes: int = 10,
    seed: int = 42,
    model_path: Path | None = None,
    initial_state: dict[str, float] | None = None,
    output_dir: Path | None = None,
    preloaded_model: Any | None = None,
    include_training_log: bool = True,
    benchmark_returns: list[float] | None = None,
    benchmark_policy: str = "caller-supplied reference",
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    if episodes < 1:
        raise ValueError("episodes must be at least one.")
    name = algorithm.upper()
    resolved_model_path = Path(model_path or MODEL_PATHS[name]).resolve()
    model = preloaded_model or load_agent(name, resolved_model_path)
    env = AgGymEnv(dataset_path=str(DATASET_PATH), mode="eval", seed=seed)
    episode_rows: list[dict[str, Any]] = []
    transition_rows: list[dict[str, Any]] = []
    diagnostic_rows: list[dict[str, float | None]] = []
    visited_states: list[np.ndarray] = []
    inference_latencies_ms: list[float] = []
    inference_memory_samples: list[dict[str, int]] = []
    value_estimation_errors: list[float] = []
    value_predictions: list[float] = []
    value_targets: list[float] = []
    gamma = float(model.gamma)
    try:
        for episode in range(episodes):
            episode_seed = seed + episode
            options = {"initial_state": initial_state} if initial_state is not None else None
            observation, reset_info = env.reset(seed=episode_seed, options=options)
            initial = dict(reset_info["state_dict"])
            episode_transitions: list[dict[str, Any]] = []
            episode_diagnostics: list[dict[str, float | None]] = []
            episode_reward = 0.0
            terminated = truncated = False
            while not (terminated or truncated):
                prior = dict(env.state)
                visited_states.append(np.asarray(observation, dtype=float).copy())
                diagnostics = inspect_prediction(model, name, observation)
                inference_memory_samples.append(process_memory())
                inference_start = time.perf_counter_ns()
                action_value, _ = model.predict(observation, deterministic=True)
                inference_latencies_ms.append((time.perf_counter_ns() - inference_start) / 1_000_000)
                inference_memory_samples.append(process_memory())
                action = int(np.asarray(action_value).item())
                if not env.action_space.contains(action):
                    raise ValueError(f"{name} predicted invalid action {action}.")
                next_observation, reward, terminated, truncated, info = env.step(action)
                diagnostics["td_error"] = calculate_td_error(
                    model, name, observation, action, float(reward),
                    next_observation, bool(terminated),
                )
                diagnostics["selected_action_q_value"] = estimate_action_value(
                    model, name, observation, action
                )
                diagnostics["bellman_residual"] = calculate_bellman_residual(
                    diagnostics["value_prediction"],
                    float(reward),
                    estimate_value_prediction(model, next_observation),
                    gamma,
                    bool(terminated),
                )
                next_state = dict(info["state"])
                row: dict[str, Any] = {
                    "algorithm": name, "model_path": str(resolved_model_path),
                    "seed": episode_seed, "episode": episode + 1, "step": int(info["step"]),
                    "action": action, "action_name": ACTION_NAMES[action], "reward": float(reward),
                    "terminated": bool(terminated), "truncated": bool(truncated),
                    "termination_reason": "crop_health_failure" if terminated else ("time_limit" if truncated else ""),
                    **_state_values(prior, "state_"),
                    **_state_values(next_state, "next_state_"),
                    "treatment_cost": float(info["treatment_cost"]),
                    "efficacy": float(info["efficacy"]),
                    "pest_control_benefit": float(info["pest_control_benefit"]),
                    "crop_health_benefit": float(info["crop_health_benefit"]),
                    "excessive_penalty": float(info["excessive_penalty"]),
                    "untreated_penalty": float(info["untreated_penalty"]),
                    **{f"diagnostic_{k}": v for k, v in diagnostics.items()},
                }
                episode_transitions.append(row)
                episode_diagnostics.append(diagnostics)
                transition_rows.append(row)
                episode_reward += float(reward)
                observation = next_observation

            final = dict(env.state)
            ag_metrics = episode_agricultural_metrics(
                initial, final, episode_transitions,
                terminated=bool(terminated), truncated=bool(truncated),
            )
            episode_rewards = [float(row["reward"]) for row in episode_transitions]
            episode_predictions = [
                row["diagnostic_value_prediction"] for row in episode_transitions
            ]
            value_estimation_errors.extend(monte_carlo_value_errors(
                episode_rewards, episode_predictions, gamma,
            ))
            observed_returns = monte_carlo_value_targets(episode_rewards, gamma)
            for prediction, observed_return in zip(episode_predictions, observed_returns):
                if prediction is not None:
                    value_predictions.append(float(prediction))
                    value_targets.append(observed_return)
            episode_rows.append({
                "algorithm": name, "model_path": str(resolved_model_path),
                "seed": episode_seed, "episode": episode + 1,
                "evaluation_config": json.dumps({"deterministic": True, "initial_state": initial_state}),
                "episode_reward": float(episode_reward),
                "discounted_episode_return": discounted_return(episode_rewards, gamma),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "termination_reason": "crop_health_failure" if terminated else ("time_limit" if truncated else ""),
                **ag_metrics,
            })
            diagnostic_rows.extend(episode_diagnostics)
    finally:
        env.close()

    episode_frame = pd.DataFrame(episode_rows)
    transition_frame = pd.DataFrame(transition_rows)
    episode_frame["moving_average_return"] = moving_average_return(
        episode_frame["episode_reward"].tolist(), window_size=50
    )
    all_actions = [int(value) for value in transition_frame["action"]]
    rewards = episode_frame["episode_reward"].tolist()
    training_artifact_dir = resolved_model_path.parent.parent
    phase2_training_summary = training_artifact_dir / "results" / "training_summary.json"
    if phase2_training_summary.is_file():
        training_log_path = training_artifact_dir / "logs" / "training_log.csv"
        training_summary_path = phase2_training_summary
        training_diagnostics_path = training_artifact_dir / "diagnostics" / "training_diagnostics.csv"
        training_memory_path = training_artifact_dir / "diagnostics" / "process_memory.csv"
        checkpoint_evaluations_path = (
            training_artifact_dir / "diagnostics" / "checkpoint_evaluations.csv"
        )
    else:
        training_log_path = TRAINING_LOG_PATHS[name]
        training_summary_path = TRAINING_SUMMARY_PATHS[name]
        training_diagnostics_path = None
        training_memory_path = None
        checkpoint_evaluations_path = None
    summary: dict[str, Any] = {
        "algorithm": name, "model_path": str(resolved_model_path), "seed": seed,
        "episodes": episodes,
        "agricultural_success_thresholds": AGRICULTURAL_SUCCESS_THRESHOLDS.copy(),
        "evaluation_config": {"deterministic": True, "initial_state": initial_state,
                              "environment": "AgGymEnv", "episode_limit": 25},
        **summarize_rewards(rewards),
        **summarize_exploration(all_actions, name, visited_states),
        **summarize_inference_latency(inference_latencies_ms),
        "mean_pest_damage_reduction_pct": float(episode_frame["pest_damage_reduction_pct"].dropna().mean())
        if episode_frame["pest_damage_reduction_pct"].notna().any() else None,
        "mean_crop_health_improvement_pct": float(episode_frame["crop_health_improvement_pct"].dropna().mean())
        if episode_frame["crop_health_improvement_pct"].notna().any() else None,
        "mean_average_treatment_intensity": float(episode_frame["average_treatment_intensity"].mean()),
        "mean_normalized_treatment_intensity": float(episode_frame["normalized_treatment_intensity"].mean()),
        "mean_total_treatment_cost": float(episode_frame["total_treatment_cost"].mean()),
        "mean_treatment_frequency": float(episode_frame["treatment_frequency"].mean()),
        "mean_treatment_changes": float(episode_frame["treatment_changes"].mean()),
        "mean_episode_length": float(episode_frame["episode_length"].mean()),
        "mean_discounted_episode_return": float(
            episode_frame["discounted_episode_return"].mean()
        ),
        "success_count": int(episode_frame["success"].sum()),
        "success_rate_pct": float(episode_frame["success"].mean() * 100.0),
        "failure_rate_pct": float((1.0 - episode_frame["success"].mean()) * 100.0),
        "episode_completion_count": int(episode_frame["episode_completed"].sum()),
        "episode_completion_rate_pct": float(
            episode_frame["episode_completed"].mean() * 100.0
        ),
        "agricultural_success_count": int(episode_frame["agricultural_success"].sum()),
        "agricultural_success_rate_pct": float(
            episode_frame["agricultural_success"].mean() * 100.0
        ),
        "agricultural_failure_rate_pct": float(
            (1.0 - episode_frame["agricultural_success"].mean()) * 100.0
        ),
        "mean_successful_episode_length": (
            float(episode_frame.loc[episode_frame["success"] == 1, "episode_length"].mean())
            if episode_frame["success"].any() else None
        ),
        "mean_failed_episode_length": (
            float(episode_frame.loc[episode_frame["success"] == 0, "episode_length"].mean())
            if (episode_frame["success"] == 0).any() else None
        ),
        "crop_health_failure_count": int(episode_frame["crop_health_failure"].sum()),
        "constraint_violation_episode_rate_pct": float(
            episode_frame["crop_health_failure"].mean() * 100.0
        ),
        "crop_health_collapse_events_per_1000_steps": float(
            episode_frame["crop_health_failure"].sum() / len(transition_frame) * 1000.0
        ),
        "episode_truncation_count": int(episode_frame["truncated"].sum()),
        "mean_initial_pest_damage": float(episode_frame["initial_pest_damage"].mean()),
        "mean_final_pest_damage": float(episode_frame["final_pest_damage"].mean()),
        "mean_initial_crop_health": float(episode_frame["initial_crop_health"].mean()),
        "mean_final_crop_health": float(episode_frame["final_crop_health"].mean()),
        "diagnostics": summarize_diagnostics(diagnostic_rows),
        "mean_absolute_value_estimation_error": (
            float(np.mean(value_estimation_errors)) if value_estimation_errors else None
        ),
        "evaluation_explained_variance": calculate_explained_variance(
            value_predictions, value_targets
        ) if value_predictions else None,
        "mean_moving_average_return": float(episode_frame["moving_average_return"].iloc[-1]),
        "moving_average_window_episodes": 50,
        "time_to_goal": {
            "applicable": False,
            "reason": "AgGymEnv has no goal-reaching state; success is survival through the 25-step horizon.",
        },
        "sample_efficiency": {
            "target_agricultural_success_rate": None,
            "budget_environment_steps": None,
            "environment_steps_to_target": None,
            "checkpoint_evaluations": [],
        },
        "training": load_training_diagnostics(
            name, training_log_path, training_summary_path,
            include_log=include_training_log,
            diagnostics_path=training_diagnostics_path,
            memory_profile_path=training_memory_path,
            checkpoint_evaluations_path=checkpoint_evaluations_path,
        ),
    }
    summary["mean_absolute_td_error"] = summary["diagnostics"]["mean_absolute_td_error"]
    summary["mean_absolute_bellman_residual"] = summary["diagnostics"]["mean_absolute_bellman_residual"]
    summary["training_duration_seconds"] = summary["training"].get("training_duration_seconds")
    summary["training_episodes_completed"] = summary["training"].get("training_episodes_completed")
    summary["training_environment_steps"] = summary["training"].get("training_timesteps")
    summary["inference_working_set_mean_bytes"] = int(np.mean(
        [sample["working_set_bytes"] for sample in inference_memory_samples]
    ))
    summary["inference_working_set_peak_bytes"] = max(
        sample["peak_working_set_bytes"] for sample in inference_memory_samples
    )
    summary["training_memory_peak_working_set_bytes"] = summary["training"].get(
        "training_peak_working_set_bytes"
    )
    summary["sample_efficiency"].update({
        "target_agricultural_success_rate": summary["training"].get(
            "sample_efficiency_target_agricultural_success_rate"
        ),
        "budget_environment_steps": summary["training"].get(
            "sample_efficiency_budget_steps"
        ),
        "environment_steps_to_target": summary["training"].get(
            "environment_steps_to_sample_efficiency_target"
        ),
        "checkpoint_evaluations": summary["training"].get("checkpoint_evaluations", []),
    })
    summary["model_parameter_count"] = int(sum(
        parameter.numel() for parameter in model.policy.parameters()
    ))
    summary["model_file_size_bytes"] = int(resolved_model_path.stat().st_size)
    summary["regret"] = None
    summary["regret_reference_policy"] = None
    if benchmark_returns is not None:
        if len(benchmark_returns) != episodes:
            raise ValueError(
                "benchmark_returns must contain one matched evaluation return per episode."
            )
        summary.update(summarize_regret(rewards, benchmark_returns))
        summary["regret_reference_policy"] = benchmark_policy
    hyperparameters = summary["training"].get("training_hyperparameters") or {}
    summary["training_exploration_schedule"] = (
        {
            "exploration_fraction": hyperparameters.get("exploration_fraction"),
            "exploration_final_epsilon": hyperparameters.get("exploration_final_eps"),
            "training_timesteps": summary["training"].get("training_timesteps"),
            "observed_schedule_available": summary["training"].get(
                "exploration_schedule_available", False
            ),
            "observed_schedule": summary["training"].get("exploration_schedule", []),
            "available": summary["training"].get("exploration_schedule_available", False),
        }
        if name == "DDQN"
        else {"available": False, "note": "Policy entropy is reported for actor-critic agents where supported."}
    )
    episode_distributions = [
        group["action"].value_counts(normalize=True).reindex(range(4), fill_value=0).to_numpy()
        for _, group in transition_frame.groupby("episode")
    ]
    consistency = [
        1.0 - 0.5 * float(np.abs(left - right).sum())
        for index, left in enumerate(episode_distributions)
        for right in episode_distributions[index + 1:]
    ]
    summary["mean_policy_consistency"] = float(np.mean(consistency)) if consistency else 1.0

    directory = Path(output_dir or OUTPUT_ROOT / "evaluations")
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"{name.lower()}_evaluation_seed_{seed}"
    episode_frame.to_csv(directory / f"{stem}_episodes.csv", index=False)
    transition_frame.to_csv(directory / f"{stem}_transitions.csv", index=False)
    (directory / f"{stem}_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    return episode_frame, transition_frame, summary


def evaluate_algorithms(
    algorithms: list[str] | tuple[str, ...] | None = None,
    episodes: int = 10,
    seed: int = 42,
    initial_state: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, Any]]]:
    episode_frames, transition_frames, summaries = [], [], {}
    benchmark_returns = evaluate_random_policy(episodes, seed, initial_state)
    for algorithm in algorithms or ("PPO", "TRPO", "DDQN", "A2C"):
        episodes_frame, transitions_frame, summary = evaluate_algorithm(
            algorithm, episodes=episodes, seed=seed, initial_state=initial_state,
            benchmark_returns=benchmark_returns, benchmark_policy="random policy",
        )
        episode_frames.append(episodes_frame)
        transition_frames.append(transitions_frame)
        summaries[algorithm.upper()] = summary
    out = OUTPUT_ROOT / "evaluations"
    out.mkdir(parents=True, exist_ok=True)
    episodes_all = pd.concat(episode_frames, ignore_index=True)
    transitions_all = pd.concat(transition_frames, ignore_index=True)
    episodes_all.to_csv(out / "episode_results.csv", index=False)
    transitions_all.to_csv(out / "transition_results.csv", index=False)
    (out / "evaluation_summary.json").write_text(json.dumps(summaries, indent=2, allow_nan=False), encoding="utf-8")
    from phase2_enhanced.evaluation.comparison import write_comparison
    write_comparison(summaries, out / "algorithm_comparison.csv")
    return episodes_all, transitions_all, summaries


def evaluate_random_policy(
    episodes: int,
    seed: int,
    initial_state: dict[str, float] | None = None,
) -> list[float]:
    if episodes < 1:
        raise ValueError("episodes must be at least one.")
    env = AgGymEnv(dataset_path=str(DATASET_PATH), mode="eval", seed=seed)
    returns = []
    try:
        for episode in range(episodes):
            episode_seed = seed + episode
            env.action_space.seed(episode_seed)
            options = {"initial_state": initial_state} if initial_state is not None else None
            observation, _ = env.reset(seed=episode_seed, options=options)
            episode_return = 0.0
            terminated = truncated = False
            while not (terminated or truncated):
                action = int(env.action_space.sample())
                observation, reward, terminated, truncated, _ = env.step(action)
                episode_return += float(reward)
            returns.append(episode_return)
    finally:
        env.close()
    return returns
