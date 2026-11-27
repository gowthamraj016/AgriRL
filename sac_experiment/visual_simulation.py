"""Display the visual farm simulation controlled by the SAC policy."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from visual_simulation import run_visual_simulation

EXPERIMENT_DIR = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--seed", type=int, default=10_001)
    parser.add_argument("--interval", type=int, default=700)
    args = parser.parse_args()
    model_path = args.model or EXPERIMENT_DIR / "models" / "agrirl_sac.zip"
    run_visual_simulation(
        str(model_path),
        seed=args.seed,
        interval=args.interval,
        algorithm="SAC",
    )


if __name__ == "__main__":
    main()
