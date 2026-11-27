"""Algorithm-appropriate value and action-distribution diagnostics."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


def inspect_prediction(model: Any, algorithm: str, observation: np.ndarray) -> dict[str, float | None]:
    result: dict[str, float | None] = {
        "q_value_mean": None,
        "q_value_max": None,
        "selected_action_q_value": None,
        "value_prediction": None,
        "policy_entropy": None,
        "td_error": None,
    }
    tensor, _ = model.policy.obs_to_tensor(observation)
    with torch.no_grad():
        if algorithm == "DDQN" and hasattr(model, "q_net"):
            q_values = model.q_net(tensor).detach().cpu().numpy().reshape(-1)
            result["q_value_mean"] = float(q_values.mean())
            result["q_value_max"] = float(q_values.max())
        elif hasattr(model.policy, "predict_values"):
            value = model.policy.predict_values(tensor).detach().cpu().numpy().reshape(-1)
            result["value_prediction"] = float(value[0])

        if algorithm != "DDQN" and hasattr(model.policy, "get_distribution"):
            distribution = model.policy.get_distribution(tensor)
            entropy = distribution.distribution.entropy()
            result["policy_entropy"] = float(entropy.mean().detach().cpu().item())
    return result


def estimate_action_value(
    model: Any,
    algorithm: str,
    observation: np.ndarray,
    action: int,
) -> float | None:
    if algorithm != "DDQN":
        return None
    if not hasattr(model, "q_net"):
        raise ValueError("DDQN action-value diagnostics require a Q network.")
    tensor, _ = model.policy.obs_to_tensor(observation)
    with torch.no_grad():
        value = model.q_net(tensor)[0, action]
    return float(value.item())


def estimate_value_prediction(model: Any, observation: np.ndarray) -> float | None:
    if not hasattr(model.policy, "predict_values"):
        return None
    tensor, _ = model.policy.obs_to_tensor(observation)
    with torch.no_grad():
        value = model.policy.predict_values(tensor).detach().cpu().numpy().reshape(-1)
    return float(value[0])


def calculate_td_error(
    model: Any,
    algorithm: str,
    observation: np.ndarray,
    action: int,
    reward: float,
    next_observation: np.ndarray,
    terminated: bool,
) -> float | None:
    if algorithm != "DDQN":
        return None
    if not hasattr(model, "q_net") or not hasattr(model, "q_net_target"):
        raise ValueError("DDQN TD error requires both current and target Q networks.")
    state_tensor, _ = model.policy.obs_to_tensor(observation)
    next_state_tensor, _ = model.policy.obs_to_tensor(next_observation)
    with torch.no_grad():
        current_q = model.q_net(state_tensor)[0, action]
        next_q = model.q_net_target(next_state_tensor).max(dim=1).values[0]
        target = float(reward)
        if not terminated:
            target += float(model.gamma) * float(next_q.item())
    return float(target - current_q.item())


def calculate_bellman_residual(
    current_value: float | None,
    reward: float,
    next_value: float | None,
    gamma: float,
    terminated: bool,
) -> float | None:
    if current_value is None or (next_value is None and not terminated):
        return None
    target = float(reward)
    if not terminated:
        target += gamma * float(next_value)
    return float(current_value - target)


def monte_carlo_value_errors(
    rewards: list[float],
    value_predictions: list[float | None],
    gamma: float,
) -> list[float]:
    targets = monte_carlo_value_targets(rewards, gamma)
    if len(targets) != len(value_predictions):
        raise ValueError("Rewards and value predictions must have the same length.")
    return [
        abs(prediction - target)
        for prediction, target in zip(value_predictions, targets)
        if prediction is not None
    ]


def monte_carlo_value_targets(rewards: list[float], gamma: float) -> list[float]:
    returns = [0.0] * len(rewards)
    running_return = 0.0
    for index in range(len(rewards) - 1, -1, -1):
        running_return = float(rewards[index]) + gamma * running_return
        returns[index] = running_return
    return returns


def calculate_explained_variance(
    value_predictions: list[float],
    observed_returns: list[float],
) -> float | None:
    if len(value_predictions) != len(observed_returns):
        raise ValueError("Value predictions and observed returns must have the same length.")
    if len(observed_returns) < 2:
        return None
    targets = np.asarray(observed_returns, dtype=float)
    predictions = np.asarray(value_predictions, dtype=float)
    target_variance = float(np.var(targets))
    if target_variance == 0.0:
        return None
    return float(1.0 - np.var(targets - predictions) / target_variance)


def summarize_diagnostics(rows: list[dict[str, float | None]]) -> dict[str, object]:
    keys = (
        "q_value_mean", "q_value_max", "selected_action_q_value", "value_prediction",
        "policy_entropy", "td_error", "bellman_residual",
    )
    summary: dict[str, object] = {}
    for key in keys:
        values = [float(row[key]) for row in rows if row.get(key) is not None]
        summary[key] = {
            "available": bool(values),
            "count": len(values),
            "mean": float(np.mean(values)) if values else None,
            "std": float(np.std(values)) if values else None,
            "minimum": float(np.min(values)) if values else None,
            "maximum": float(np.max(values)) if values else None,
        }
    td_errors = [abs(float(row["td_error"])) for row in rows if row.get("td_error") is not None]
    residuals = [
        abs(float(row["bellman_residual"]))
        for row in rows if row.get("bellman_residual") is not None
    ]
    summary["mean_absolute_td_error"] = float(np.mean(td_errors)) if td_errors else None
    summary["mean_absolute_bellman_residual"] = float(np.mean(residuals)) if residuals else None
    return summary
