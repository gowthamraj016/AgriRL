"""Controlled, valid initial-condition scenarios for the existing AgGymEnv."""

from pathlib import Path
from typing import Any

import pandas as pd

from phase2_enhanced.config import OUTPUT_ROOT
from phase2_enhanced.evaluation.common_evaluator import evaluate_algorithm, load_agent

SCENARIOS: dict[str, dict[str, float]] = {
    "low_pest": {"pest_damage": 10, "crop_health": 75, "crop_stress": 25, "temperature": 25, "humidity": 60, "soil_moisture": 35, "ndvi": 0.70, "crop_growth_stage": 2, "pest_hotspots": 0},
    "moderate_pest": {"pest_damage": 45, "crop_health": 65, "crop_stress": 35, "temperature": 25, "humidity": 60, "soil_moisture": 35, "ndvi": 0.62, "crop_growth_stage": 2, "pest_hotspots": 0},
    "high_pest": {"pest_damage": 85, "crop_health": 50, "crop_stress": 50, "temperature": 25, "humidity": 60, "soil_moisture": 35, "ndvi": 0.50, "crop_growth_stage": 2, "pest_hotspots": 0},
    "low_crop_health": {"pest_damage": 40, "crop_health": 15, "crop_stress": 85, "temperature": 25, "humidity": 60, "soil_moisture": 35, "ndvi": 0.25, "crop_growth_stage": 2, "pest_hotspots": 0},
    "high_crop_health": {"pest_damage": 35, "crop_health": 90, "crop_stress": 10, "temperature": 25, "humidity": 60, "soil_moisture": 35, "ndvi": 0.85, "crop_growth_stage": 2, "pest_hotspots": 0},
    "low_soil_moisture": {"pest_damage": 40, "crop_health": 65, "crop_stress": 35, "temperature": 25, "humidity": 60, "soil_moisture": 5, "ndvi": 0.62, "crop_growth_stage": 2, "pest_hotspots": 0},
    "high_soil_moisture": {"pest_damage": 40, "crop_health": 65, "crop_stress": 35, "temperature": 25, "humidity": 60, "soil_moisture": 85, "ndvi": 0.62, "crop_growth_stage": 2, "pest_hotspots": 0},
    "high_humidity": {"pest_damage": 40, "crop_health": 65, "crop_stress": 35, "temperature": 25, "humidity": 95, "soil_moisture": 35, "ndvi": 0.62, "crop_growth_stage": 2, "pest_hotspots": 0},
    "pest_hotspot": {"pest_damage": 45, "crop_health": 60, "crop_stress": 40, "temperature": 25, "humidity": 60, "soil_moisture": 35, "ndvi": 0.58, "crop_growth_stage": 2, "pest_hotspots": 1},
    "early_growth_stage": {"pest_damage": 40, "crop_health": 65, "crop_stress": 35, "temperature": 25, "humidity": 60, "soil_moisture": 35, "ndvi": 0.62, "crop_growth_stage": 1, "pest_hotspots": 0},
    "late_growth_stage": {"pest_damage": 40, "crop_health": 65, "crop_stress": 35, "temperature": 25, "humidity": 60, "soil_moisture": 35, "ndvi": 0.62, "crop_growth_stage": 4, "pest_hotspots": 0},
}


def add_robustness_gaps(results: pd.DataFrame) -> pd.DataFrame:
    required = {"scenario", "algorithm", "episode_reward", "success"}
    if not required.issubset(results.columns):
        raise ValueError(f"Robustness results are missing columns: {sorted(required - set(results.columns))}")
    nominal = results[results["scenario"] == "nominal"]
    if nominal.empty:
        raise ValueError("Robustness gaps require nominal evaluation episodes.")
    scenario_means = results.groupby(["algorithm", "scenario"]).agg(
        mean_return=("episode_reward", "mean"),
        success_rate=("success", "mean"),
    )
    nominal_means = scenario_means.xs("nominal", level="scenario")
    missing_algorithms = set(results["algorithm"]) - set(nominal_means.index)
    if missing_algorithms:
        raise ValueError(f"Nominal results are missing algorithms: {sorted(missing_algorithms)}")
    result = results.copy()
    result["robustness_gap"] = result.apply(
        lambda row: float(
            nominal_means.loc[row["algorithm"], "mean_return"]
            - scenario_means.loc[(row["algorithm"], row["scenario"]), "mean_return"]
        ),
        axis=1,
    )
    result["success_rate_gap_pp"] = result.apply(
        lambda row: float(
            (
                nominal_means.loc[row["algorithm"], "success_rate"]
                - scenario_means.loc[(row["algorithm"], row["scenario"]), "success_rate"]
            ) * 100.0
        ),
        axis=1,
    )
    return result


def run_robustness(
    algorithms: list[str] | None = None,
    scenarios: list[str] | None = None,
    episodes: int = 1,
    seed: int = 42,
) -> pd.DataFrame:
    selected_algorithms = algorithms or ["PPO", "TRPO", "DDQN", "A2C"]
    selected_scenarios = scenarios or list(SCENARIOS)
    unknown = set(selected_scenarios) - set(SCENARIOS)
    if unknown:
        raise ValueError(f"Unknown robustness scenarios: {sorted(unknown)}")
    output = OUTPUT_ROOT / "robustness"
    output.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    agents = {algorithm.upper(): load_agent(algorithm) for algorithm in selected_algorithms}
    for algorithm in selected_algorithms:
        name = algorithm.upper()
        episode_frame, _, _ = evaluate_algorithm(
            name,
            episodes=episodes,
            seed=seed,
            output_dir=output / "nominal" / name.lower(),
            preloaded_model=agents[name],
            include_training_log=False,
        )
        frame = episode_frame.copy()
        frame.insert(0, "scenario", "nominal")
        rows.extend(frame.to_dict(orient="records"))
    for scenario in selected_scenarios:
        for algorithm in selected_algorithms:
            name = algorithm.upper()
            episode_frame, _, _ = evaluate_algorithm(
                name,
                episodes=episodes,
                seed=seed,
                initial_state=SCENARIOS[scenario],
                output_dir=output / scenario / name.lower(),
                preloaded_model=agents[name],
                include_training_log=False,
            )
            frame = episode_frame.copy()
            frame.insert(0, "scenario", scenario)
            rows.extend(frame.to_dict(orient="records"))
    result = add_robustness_gaps(pd.DataFrame(rows))
    result.to_csv(output / "robustness_results.csv", index=False)
    return result
