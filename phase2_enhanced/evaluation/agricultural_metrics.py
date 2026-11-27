"""Agricultural outcome metrics using AgGym state and info values."""

from collections.abc import Mapping, Sequence

from phase2_enhanced.config import AGRICULTURAL_SUCCESS_THRESHOLDS


def percentage_change(initial: float, final: float, *, improvement: bool) -> float | None:
    if initial == 0:
        return None
    change = (final - initial) / abs(initial) * 100.0
    return float(change if improvement else -change)


def episode_agricultural_metrics(
    initial_state: Mapping[str, float],
    final_state: Mapping[str, float],
    transitions: Sequence[Mapping[str, object]],
    *,
    terminated: bool,
    truncated: bool,
) -> dict[str, float | int | None]:
    actions = [int(row["action"]) for row in transitions]
    costs = [float(row.get("treatment_cost", 0.0)) for row in transitions]
    initial_pest = float(initial_state["pest_damage"])
    final_pest = float(final_state["pest_damage"])
    initial_health = float(initial_state["crop_health"])
    final_health = float(final_state["crop_health"])
    return {
        "initial_pest_damage": initial_pest,
        "final_pest_damage": final_pest,
        "pest_damage_reduction_pct": percentage_change(initial_pest, final_pest, improvement=False),
        "pest_control_effectiveness_pct": percentage_change(initial_pest, final_pest, improvement=False),
        "initial_crop_health": initial_health,
        "final_crop_health": final_health,
        "crop_health_improvement_pct": percentage_change(initial_health, final_health, improvement=True),
        "average_treatment_intensity": float(sum(actions) / len(actions)) if actions else 0.0,
        "normalized_treatment_intensity": float(sum(actions) / (3.0 * len(actions))) if actions else 0.0,
        "total_treatment_cost": float(sum(costs)),
        "treatment_frequency": int(sum(action > 0 for action in actions)),
        "treatment_changes": int(sum(a != b for a, b in zip(actions, actions[1:]))),
        "episode_length": len(transitions),
        "crop_health_failure": int(final_health <= 5.0),
        "episode_completed": int(truncated and not terminated),
        "success": int(truncated and not terminated),
        "agricultural_success": int(
            truncated
            and not terminated
            and final_pest <= AGRICULTURAL_SUCCESS_THRESHOLDS["maximum_final_pest_damage"]
            and final_health >= AGRICULTURAL_SUCCESS_THRESHOLDS["minimum_final_crop_health"]
        ),
        "action_distribution": {str(action): actions.count(action) for action in range(4)},
    }
