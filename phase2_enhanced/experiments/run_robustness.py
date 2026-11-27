"""Run controlled agricultural initial-condition scenarios."""

import argparse

from phase2_enhanced.evaluation.robustness_tests import SCENARIOS, run_robustness
from phase2_enhanced.visualization.plots import generate_robustness_plot


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--algorithms", nargs="+", default=["PPO", "TRPO", "DDQN", "A2C"])
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=None)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = run_robustness(args.algorithms, args.scenarios, args.episodes, args.seed)
    generate_robustness_plot(result)
    print(f"Saved {len(result)} scenario episodes.")


if __name__ == "__main__":
    main()
