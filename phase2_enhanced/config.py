"""Paths and model registrations for the Phase 2 tools."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PHASE2_ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = PHASE2_ROOT / "outputs"
DATASET_PATH = PROJECT_ROOT / "agriculture_dataset.csv"
DEFAULT_SEEDS = (42, 123, 2026)
DEFAULT_EPISODES = 10
AGRICULTURAL_SUCCESS_THRESHOLDS = {
    "maximum_final_pest_damage": 20.0,
    "minimum_final_crop_health": 50.0,
}
SAMPLE_EFFICIENCY_TARGET = 0.80
SAMPLE_EFFICIENCY_BUDGET = 60_000
SAMPLE_EFFICIENCY_EVALUATION_INTERVAL = 5_000
SAMPLE_EFFICIENCY_EVALUATION_EPISODES = 10
SAMPLE_EFFICIENCY_EVALUATION_SEEDS = tuple(range(9100, 9110))
ACTION_NAMES = {
    0: "No Treatment",
    1: "Low Treatment",
    2: "Medium Treatment",
    3: "High Treatment",
}

# The 8-observation PPO checkpoint in results/ppo_agrirl_model.zip is incompatible
# with the current 9-observation environment and is intentionally not registered.
MODEL_PATHS = {
    "PPO": PROJECT_ROOT / "models" / "agrirl_ppo_improved.zip",
    "TRPO": PROJECT_ROOT / "trpo_experiment" / "models" / "agrirl_trpo.zip",
    "DDQN": PROJECT_ROOT / "ddqn_experiment" / "models" / "agrirl_ddqn.zip",
    "A2C": PROJECT_ROOT / "a2c_experiment" / "models" / "agrirl_a2c.zip",
}

TRAINING_LOG_PATHS = {
    "PPO": PROJECT_ROOT / "results" / "training_log.csv",
    "TRPO": PROJECT_ROOT / "trpo_experiment" / "logs" / "training_log.csv",
    "DDQN": PROJECT_ROOT / "ddqn_experiment" / "logs" / "training_log.csv",
    "A2C": PROJECT_ROOT / "a2c_experiment" / "logs" / "training_log.csv",
}

TRAINING_SUMMARY_PATHS = {
    "PPO": PROJECT_ROOT / "results" / "training_summary.json",
    "TRPO": PROJECT_ROOT / "trpo_experiment" / "results" / "training_summary.json",
    "DDQN": PROJECT_ROOT / "ddqn_experiment" / "results" / "training_summary.json",
    "A2C": PROJECT_ROOT / "a2c_experiment" / "results" / "training_summary.json",
}
