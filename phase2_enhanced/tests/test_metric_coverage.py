import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from phase2_enhanced.evaluation.convergence_metrics import (
    load_training_diagnostics,
    steps_to_target,
)
from phase2_enhanced.evaluation.agricultural_metrics import episode_agricultural_metrics
from phase2_enhanced.evaluation.exploration_metrics import summarize_state_visitation
from phase2_enhanced.evaluation.process_memory import process_memory
from phase2_enhanced.evaluation.reward_metrics import (
    discounted_return,
    moving_average_return,
    summarize_regret,
    summarize_rewards,
)
from phase2_enhanced.evaluation.robustness_tests import add_robustness_gaps
from phase2_enhanced.evaluation.value_metrics import (
    calculate_bellman_residual,
    calculate_explained_variance,
    monte_carlo_value_errors,
    summarize_diagnostics,
)


class MetricCoverageTests(unittest.TestCase):
    def test_completion_and_agricultural_success_are_distinct(self):
        state = {
            "pest_damage": 20.0, "crop_health": 50.0, "crop_stress": 50.0,
            "temperature": 25.0, "humidity": 60.0, "soil_moisture": 35.0,
            "ndvi": 0.62, "crop_growth_stage": 2.0, "pest_hotspots": 0.0,
        }
        successful = episode_agricultural_metrics(
            state, state, [], terminated=False, truncated=True
        )
        self.assertEqual(successful["episode_completed"], 1)
        self.assertEqual(successful["agricultural_success"], 1)
        poorer_crop = dict(state, crop_health=49.9)
        partial = episode_agricultural_metrics(
            state, poorer_crop, [], terminated=False, truncated=True
        )
        self.assertEqual(partial["episode_completed"], 1)
        self.assertEqual(partial["agricultural_success"], 0)
        failed = episode_agricultural_metrics(
            state, state, [], terminated=True, truncated=False
        )
        self.assertEqual(failed["episode_completed"], 0)

    def test_process_memory_reports_working_set(self):
        memory = process_memory()
        self.assertGreater(memory["working_set_bytes"], 0)
        self.assertGreaterEqual(
            memory["peak_working_set_bytes"], memory["working_set_bytes"]
        )

    def test_training_logs_serialize_missing_values_as_null(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            log_path = Path(temporary_directory) / "training_log.csv"
            pd.DataFrame([
                {"timestep": 25, "episode": 1, "reward": 2.0, "reward_moving_avg": float("nan")},
            ]).to_csv(log_path, index=False)
            diagnostics = load_training_diagnostics(
                "PPO", log_path, Path(temporary_directory) / "missing_summary.json"
            )
            json.dumps(diagnostics, allow_nan=False)
            self.assertIsNone(diagnostics["training_log"][0]["reward_moving_avg"])

    def test_exploration_schedule_uses_post_update_timestep(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            profile_path = Path(temporary_directory) / "process_memory.csv"
            pd.DataFrame([{
                "timestep": 101,
                "exploration_timestep": 100,
                "exploration_rate": 0.9,
                "working_set_bytes": 100,
                "peak_working_set_bytes": 100,
            }]).to_csv(profile_path, index=False)
            diagnostics = load_training_diagnostics(
                "DDQN",
                Path(temporary_directory) / "training_log.csv",
                Path(temporary_directory) / "training_summary.json",
                memory_profile_path=profile_path,
            )
            self.assertEqual(
                diagnostics["exploration_schedule"],
                [{"timestep": 100.0, "exploration_rate": 0.9}],
            )

    def test_return_statistics_use_sample_standard_deviation_and_t_interval(self):
        summary = summarize_rewards([8.0, 10.0, 12.0])
        self.assertEqual(summary["mean_episode_reward"], 10.0)
        self.assertEqual(summary["std_episode_reward"], 2.0)
        self.assertLess(summary["mean_episode_reward_ci_95_low"], 10.0)
        self.assertGreater(summary["mean_episode_reward_ci_95_high"], 10.0)
        self.assertEqual(summary["confidence_interval_method"], "two-sided Student's t interval")
        self.assertIsNone(summarize_rewards([8.0])["std_episode_reward"])

    def test_moving_average_and_regret(self):
        self.assertEqual(moving_average_return([10.0, 12.0, 8.0], 2), [10.0, 11.0, 10.0])
        self.assertEqual(summarize_regret([82.0], [100.0])["regret"], 18.0)
        self.assertAlmostEqual(discounted_return([1.0, 1.0, 10.0], 0.9), 10.0)

    def test_discretized_coverage_and_visitation_entropy(self):
        metrics = summarize_state_visitation([
            np.array([0.1, 0.2]),
            np.array([0.1, 0.2]),
            np.array([0.9, 0.9]),
        ])
        self.assertEqual(metrics["visited_discretized_states"], 2)
        self.assertEqual(metrics["discretized_state_space_size"], 25)
        self.assertAlmostEqual(metrics["state_visitation_entropy"], 0.6365141683)

    def test_value_and_bellman_diagnostics(self):
        errors = monte_carlo_value_errors([1.0, 2.0], [2.0, 2.0], gamma=0.5)
        self.assertEqual(errors, [0.0, 0.0])
        self.assertEqual(calculate_explained_variance([1.0, 2.0], [1.0, 2.0]), 1.0)
        self.assertAlmostEqual(
            calculate_bellman_residual(5.0, 1.0, 6.0, gamma=0.5, terminated=False),
            1.0,
        )
        diagnostics = summarize_diagnostics([
            {"td_error": -2.0, "bellman_residual": 1.0},
            {"td_error": 1.0, "bellman_residual": -3.0},
        ])
        self.assertEqual(diagnostics["mean_absolute_td_error"], 1.5)
        self.assertEqual(diagnostics["mean_absolute_bellman_residual"], 2.0)

    def test_steps_to_target_and_robustness_gap(self):
        self.assertEqual(steps_to_target([100, 200, 300], [1.0, 2.0, 4.0], 3.0), 300)
        self.assertIsNone(steps_to_target([100, 200], [1.0, 2.0], 3.0))
        results = pd.DataFrame([
            {"algorithm": "PPO", "scenario": "nominal", "episode_reward": 10.0, "success": 1},
            {"algorithm": "PPO", "scenario": "nominal", "episode_reward": 12.0, "success": 1},
            {"algorithm": "PPO", "scenario": "dry", "episode_reward": 5.0, "success": 0},
        ])
        with_gaps = add_robustness_gaps(results)
        self.assertEqual(with_gaps.iloc[2]["robustness_gap"], 6.0)
        self.assertEqual(with_gaps.iloc[2]["success_rate_gap_pp"], 100.0)


if __name__ == "__main__":
    unittest.main()
