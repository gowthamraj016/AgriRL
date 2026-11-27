import unittest

import numpy as np

from phase2_enhanced.demo.simulation_controller import SimulationController


class SimulationTests(unittest.TestCase):
    def test_reset_step_uses_real_environment_and_is_reproducible(self):
        state = {"pest_damage": 40, "crop_health": 70, "crop_stress": 30,
                 "temperature": 25, "humidity": 60, "soil_moisture": 35,
                 "ndvi": 0.7, "crop_growth_stage": 2, "pest_hotspots": 0}
        controller = SimulationController("PPO", seed=9)
        try:
            first = controller.reset(state)
            controller.step()
            second = controller.reset(state)
            self.assertEqual(first, second)
            result = controller.step()
            self.assertEqual(result["step"], 1)
            self.assertTrue(controller.env.action_space.contains(result["action"]))
            self.assertTrue(np.isfinite(result["reward"]))
            self.assertEqual(result["state"], controller.env.state)
        finally:
            controller.close()


if __name__ == "__main__":
    unittest.main()
