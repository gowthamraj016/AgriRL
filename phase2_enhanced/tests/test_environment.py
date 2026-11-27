import unittest

import numpy as np

from agrirl_env import AgGymEnv
from phase2_enhanced.config import DATASET_PATH


class EnvironmentTests(unittest.TestCase):
    def test_reset_and_step_follow_spaces_and_end_at_limit(self):
        env = AgGymEnv(dataset_path=str(DATASET_PATH), mode="eval", max_episode_steps=25)
        try:
            observation, _ = env.reset(seed=42)
            self.assertTrue(env.observation_space.contains(observation))
            self.assertEqual(observation.shape, (9,))
            for step in range(25):
                observation, reward, terminated, truncated, _ = env.step(0)
                self.assertTrue(env.action_space.contains(0))
                self.assertTrue(env.observation_space.contains(observation))
                self.assertTrue(np.isfinite(reward))
                if terminated or truncated:
                    self.assertLessEqual(step + 1, 25)
                    break
            self.assertTrue(terminated or truncated)
            self.assertTrue(truncated or env.state["crop_health"] <= 5.0)
        finally:
            env.close()

    def test_controlled_initial_state_resets_reproducibly(self):
        env = AgGymEnv(dataset_path=str(DATASET_PATH), mode="eval")
        state = {"pest_damage": 55, "crop_health": 70, "crop_stress": 30,
                 "temperature": 25, "humidity": 60, "soil_moisture": 35,
                 "ndvi": 0.7, "crop_growth_stage": 2, "pest_hotspots": 0}
        try:
            first, _ = env.reset(seed=99, options={"initial_state": state})
            env.step(2)
            second, info = env.reset(seed=99, options={"initial_state": state})
            np.testing.assert_array_equal(first, second)
            self.assertEqual(info["state_dict"], state)
        finally:
            env.close()
