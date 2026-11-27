"""Reward summaries derived from real environment returns."""

from collections.abc import Sequence

import numpy as np
from scipy.stats import t


def moving_average_return(
    rewards: Sequence[float],
    window_size: int = 50,
) -> list[float]:
    if window_size < 1:
        raise ValueError("window_size must be at least one.")
    values = np.asarray(rewards, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Rewards must contain only finite values.")
    if values.size == 0:
        return []
    cumulative = np.cumsum(np.insert(values, 0, 0.0))
    averages = []
    for index in range(values.size):
        start = max(0, index - window_size + 1)
        count = index - start + 1
        averages.append(float((cumulative[index + 1] - cumulative[start]) / count))
    return averages


def discounted_return(rewards: Sequence[float], gamma: float) -> float:
    values = np.asarray(rewards, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Rewards must contain only finite values.")
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be between zero and one.")
    discounts = np.power(gamma, np.arange(values.size, dtype=float))
    return float(np.dot(values, discounts))


def summarize_regret(
    evaluated_returns: Sequence[float],
    reference_returns: Sequence[float],
) -> dict[str, float | int]:
    evaluated = np.asarray(evaluated_returns, dtype=float)
    reference = np.asarray(reference_returns, dtype=float)
    if evaluated.size == 0 or reference.size == 0:
        raise ValueError("Regret requires non-empty evaluated and reference returns.")
    if not np.isfinite(evaluated).all() or not np.isfinite(reference).all():
        raise ValueError("Regret returns must contain only finite values.")
    return {
        "regret": float(reference.mean() - evaluated.mean()),
        "reference_mean_return": float(reference.mean()),
        "reference_episode_count": int(reference.size),
    }


def summarize_rewards(rewards: Sequence[float]) -> dict[str, float | int | None]:
    values = np.asarray(rewards, dtype=float)
    if values.size == 0:
        raise ValueError("At least one episode reward is required.")
    if not np.isfinite(values).all():
        raise ValueError("Episode rewards must contain only finite values.")
    sample_std = float(values.std(ddof=1)) if values.size > 1 else None
    if sample_std is None:
        ci_low = ci_high = None
    else:
        half_width = float(t.ppf(0.975, df=values.size - 1) * sample_std / np.sqrt(values.size))
        ci_low = float(values.mean() - half_width)
        ci_high = float(values.mean() + half_width)
    return {
        "episode_count": int(values.size),
        "mean_episode_reward": float(values.mean()),
        "median_episode_reward": float(np.median(values)),
        "std_episode_reward": sample_std,
        "minimum_episode_reward": float(values.min()),
        "maximum_episode_reward": float(values.max()),
        "cumulative_reward": float(values.sum()),
        "mean_episode_reward_ci_95_low": ci_low,
        "mean_episode_reward_ci_95_high": ci_high,
        "confidence_interval_method": "two-sided Student's t interval",
    }
