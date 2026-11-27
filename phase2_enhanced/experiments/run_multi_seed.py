"""Aggregate separate checkpoint files for independent training seeds."""

import argparse
from pathlib import Path

from phase2_enhanced.config import DEFAULT_SEEDS
from phase2_enhanced.evaluation.multi_seed_evaluation import run_multi_seed
from phase2_enhanced.evaluation.multi_seed_training import train_seed_models
from phase2_enhanced.visualization.plots import generate_multi_seed_plot


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Supply one distinct trained model file for every training seed."
    )
    parser.add_argument("--algorithm", required=True, choices=["PPO", "TRPO", "DDQN", "A2C"])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--models", nargs="+", metavar="SEED=PATH")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--evaluation-seed", type=int, default=42)
    parser.add_argument(
        "--train", action="store_true",
        help="Train seed-specific checkpoints with the existing Phase 1 hyperparameters.",
    )
    parser.add_argument(
        "--training-timesteps", type=int, default=None,
        help="Optional timestep override; defaults to each Phase 1 trainer's existing 60000.",
    )
    args = parser.parse_args()
    if args.train:
        if args.models:
            parser.error("Do not combine --train with --models; seed checkpoints are created by the existing trainers.")
        models = train_seed_models([args.algorithm], tuple(args.seeds), args.training_timesteps)[args.algorithm]
    else:
        if not args.models:
            parser.error("Supply --models SEED=PATH entries or select --train.")
        models = {}
        for item in args.models:
            seed_text, separator, path_text = item.partition("=")
            if not separator:
                parser.error(f"Invalid model mapping {item!r}; expected SEED=PATH.")
            models[int(seed_text)] = Path(path_text)
    per_seed, aggregate = run_multi_seed(
        args.algorithm, models, tuple(args.seeds), args.episodes, args.evaluation_seed
    )
    generate_multi_seed_plot(per_seed)
    print(per_seed.to_string(index=False))
    print(aggregate.to_string(index=False))


if __name__ == "__main__":
    main()
