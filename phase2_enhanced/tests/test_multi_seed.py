import unittest

from phase2_enhanced.config import MODEL_PATHS
from phase2_enhanced.evaluation.multi_seed_evaluation import run_multi_seed


class MultiSeedTests(unittest.TestCase):
    def test_requires_a_checkpoint_for_each_seed(self):
        with self.assertRaisesRegex(ValueError, "missing mappings"):
            run_multi_seed("PPO", {42: MODEL_PATHS["PPO"]}, seeds=(42, 123, 2026))

    def test_rejects_reusing_one_checkpoint_for_multiple_training_seeds(self):
        same_checkpoint = MODEL_PATHS["PPO"]
        paths = {seed: same_checkpoint for seed in (42, 123, 2026)}
        with self.assertRaisesRegex(ValueError, "distinct checkpoint"):
            run_multi_seed("PPO", paths, seeds=(42, 123, 2026))


if __name__ == "__main__":
    unittest.main()
