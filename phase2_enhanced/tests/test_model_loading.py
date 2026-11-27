import unittest

import numpy as np

from phase2_enhanced.config import MODEL_PATHS
from phase2_enhanced.evaluation.common_evaluator import load_agent


class ModelLoadingTests(unittest.TestCase):
    def test_all_registered_checkpoints_load_and_predict(self):
        observation = np.zeros(9, dtype=np.float32)
        for algorithm, path in MODEL_PATHS.items():
            with self.subTest(algorithm=algorithm):
                self.assertTrue(path.is_file())
                model = load_agent(algorithm, path)
                action, _ = model.predict(observation, deterministic=True)
                self.assertTrue(model.action_space.contains(int(np.asarray(action).item())))


if __name__ == "__main__":
    unittest.main()
