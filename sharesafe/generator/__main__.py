"""Generate synthetic order screenshots: python -m sharesafe.generator --count 5 --out data/generated"""

from __future__ import annotations

import argparse
from pathlib import Path

from sharesafe.generator.build import generate_many


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate fake order-confirmation screenshots with label files.")
    parser.add_argument("--count", type=int, default=5, help="number of images")
    parser.add_argument("--first-seed", type=int, default=1, help="seed of the first image (the image number)")
    parser.add_argument("--out", type=Path, default=Path("data/generated"), help="output folder (git-ignored)")
    args = parser.parse_args()

    seeds = list(range(args.first_seed, args.first_seed + args.count))
    generate_many(seeds, args.out)
    print(f"wrote {len(seeds)} images with label files to {args.out}")


if __name__ == "__main__":
    main()
