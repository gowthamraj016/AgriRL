"""Treatment-policy statistics derived from recorded actions."""

import numpy as np


def summarize_actions(actions: list[int]) -> dict[str, object]:
    if not actions:
        return {"action_counts": {}, "action_frequencies": {}, "action_entropy": 0.0,
                "distinct_actions": 0, "treatment_switches": 0}
    counts = np.bincount(np.asarray(actions, dtype=int), minlength=4)
    frequencies = counts / counts.sum()
    nonzero = frequencies[frequencies > 0]
    return {
        "action_counts": {str(i): int(value) for i, value in enumerate(counts)},
        "action_frequencies": {str(i): float(value) for i, value in enumerate(frequencies)},
        "action_entropy": float(-(nonzero * np.log(nonzero)).sum()),
        "distinct_actions": int(np.count_nonzero(counts)),
        "treatment_switches": int(sum(a != b for a, b in zip(actions, actions[1:]))),
    }


def summarize_inference_latency(latencies_ms: list[float]) -> dict[str, float | int]:
    values = np.asarray(latencies_ms, dtype=float)
    if values.size == 0 or not np.isfinite(values).all() or np.any(values < 0.0):
        raise ValueError("Inference latencies must be a non-empty list of finite non-negative values.")
    return {
        "inference_latency_count": int(values.size),
        "mean_inference_latency_ms": float(values.mean()),
        "median_inference_latency_ms": float(np.median(values)),
        "p95_inference_latency_ms": float(np.percentile(values, 95)),
        "max_inference_latency_ms": float(values.max()),
    }
