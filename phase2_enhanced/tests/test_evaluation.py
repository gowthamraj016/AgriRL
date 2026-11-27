import tempfile
import unittest
from pathlib import Path

from phase2_enhanced.evaluation.common_evaluator import evaluate_algorithm


class EvaluationTests(unittest.TestCase):
    def test_evaluator_records_and_persists_real_episode(self):
        with tempfile.TemporaryDirectory() as directory:
            episodes, transitions, summary = evaluate_algorithm(
                "PPO",
                episodes=1,
                seed=777,
                initial_state={
                    "pest_damage": 45, "crop_health": 65, "crop_stress": 35,
                    "temperature": 25, "humidity": 60, "soil_moisture": 35,
                    "ndvi": 0.62, "crop_growth_stage": 2, "pest_hotspots": 0,
                },
                output_dir=Path(directory),
            )
            self.assertEqual(len(episodes), 1)
            self.assertGreater(len(transitions), 0)
            self.assertEqual(episodes.iloc[0]["algorithm"], "PPO")
            self.assertEqual(len(transitions), episodes.iloc[0]["episode_length"])
            self.assertTrue((Path(directory) / "ppo_evaluation_seed_777_summary.json").is_file())
            self.assertIn("diagnostics", summary)
            self.assertIn("success_rate_pct", summary)
            self.assertIn("episode_completion_rate_pct", summary)
            self.assertIn("agricultural_success_rate_pct", summary)
            self.assertIn("inference_working_set_peak_bytes", summary)
            self.assertIn("discretized_state_coverage_pct", summary)
            self.assertIn("mean_inference_latency_ms", summary)
            self.assertIsNone(summary["regret"])


if __name__ == "__main__":
    unittest.main()
