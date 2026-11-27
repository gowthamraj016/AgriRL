"""Evaluate the SAC policy on held-out AgriRL conditions and save plots."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluate_ppo import evaluate_unseen_environment

EXPERIMENT_DIR = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=60)
    parser.add_argument("--seed", type=int, default=10_000)
    parser.add_argument("--model-path", type=Path)
    args = parser.parse_args()
    model_path = args.model_path or EXPERIMENT_DIR / "models" / "agrirl_sac.zip"
    evaluate_unseen_environment(
        algorithm="SAC",
        model_path=str(model_path),
        num_episodes=args.episodes,
        eval_seed_start=args.seed,
        results_dir=str(EXPERIMENT_DIR / "results"),
        plots_dir=str(EXPERIMENT_DIR / "results" / "plots"),
    )


if __name__ == "__main__":
    main()
