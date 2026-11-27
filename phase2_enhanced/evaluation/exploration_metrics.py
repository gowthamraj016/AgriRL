"""Exploration diagnostics distinct from deterministic evaluation behavior."""

import numpy as np

from .policy_metrics import summarize_actions


def summarize_state_visitation(
    states: list[np.ndarray],
    bins_per_dimension: int = 5,
) -> dict[str, float | int]:
    if bins_per_dimension < 1:
        raise ValueError("bins_per_dimension must be at least one.")
    values = np.asarray(states, dtype=float)
    if values.ndim != 2 or values.shape[0] == 0:
        raise ValueError("At least one state vector is required.")
    if not np.isfinite(values).all():
        raise ValueError("State vectors must contain only finite values.")
    if np.any(values < 0.0) or np.any(values > 1.0):
        raise ValueError("AgGymEnv observations must be normalized to [0, 1].")
    discretized = np.minimum(
        (values * bins_per_dimension).astype(int),
        bins_per_dimension - 1,
    )
    _, counts = np.unique(discretized, axis=0, return_counts=True)
    probabilities = counts / counts.sum()
    possible_states = bins_per_dimension ** values.shape[1]
    return {
        "visited_discretized_states": int(counts.size),
        "discretized_state_space_size": int(possible_states),
        "discretized_state_coverage_pct": float(counts.size / possible_states * 100.0),
        "state_visitation_entropy": float(-(probabilities * np.log(probabilities)).sum()),
        "state_visitation_entropy_unit": "nats",
        "state_bins_per_dimension": bins_per_dimension,
    }


def summarize_exploration(
    actions: list[int],
    algorithm: str,
    states: list[np.ndarray] | None = None,
) -> dict[str, object]:
    result = summarize_actions(actions)
    result["evaluation_mode"] = "deterministic"
    result["training_exploration"] = (
        "DDQN epsilon schedule is surfaced from training metadata when available; deterministic evaluation uses greedy Q action."
        if algorithm == "DDQN"
        else "Training exploration is not inferred from deterministic evaluation actions."
    )
    if states is not None:
        result.update(summarize_state_visitation(states))
    return result
