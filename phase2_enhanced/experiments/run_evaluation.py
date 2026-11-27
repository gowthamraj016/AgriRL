"""Run deterministic evaluation and generate figures from real episodes."""

import argparse

from phase2_enhanced.evaluation.common_evaluator import evaluate_algorithms
from phase2_enhanced.visualization.plots import generate_evaluation_plots
from phase2_enhanced.visualization.report_generator import generate_report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--algorithms", nargs="+", default=["PPO", "TRPO", "DDQN", "A2C"])
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    episode_frame, transition_frame, summaries = evaluate_algorithms(
        args.algorithms, args.episodes, args.seed
    )
    generate_evaluation_plots(episode_frame, transition_frame, summaries)
    generate_report(summaries)
    print(f"Evaluated {len(summaries)} algorithms over {args.episodes} episodes.")


if __name__ == "__main__":
    main()
