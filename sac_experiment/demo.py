"""Run AgriRL's interactive decision demo with the SAC experiment checkpoint."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from demo import run_demonstration


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pest", type=float)
    parser.add_argument("--health", type=float)
    parser.add_argument("--stress", type=float)
    parser.add_argument("--temp", type=float)
    parser.add_argument("--humidity", type=float)
    parser.add_argument("--moisture", type=float)
    parser.add_argument("--ndvi", type=float)
    args = parser.parse_args()
    args.algorithm = "SAC"
    run_demonstration(args)


if __name__ == "__main__":
    main()
