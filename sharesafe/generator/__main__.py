"""Generate synthetic order screenshots.

python -m sharesafe.generator --count 5 --variant id_clue --out data/generated
python -m sharesafe.generator --prototype-set --out data/prototype
"""

from __future__ import annotations

import argparse
from pathlib import Path

from sharesafe.generator.build import PROTOTYPE_SET, generate_many, generate_prototype_set
from sharesafe.generator.clues import VARIANTS


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate fake order-confirmation screenshots with label files.")
    parser.add_argument("--count", type=int, default=5, help="number of images")
    parser.add_argument("--first-seed", type=int, default=1, help="seed of the first image (the image number)")
    parser.add_argument("--variant", choices=VARIANTS, default="clean", help="screenshot type (clue or control)")
    parser.add_argument("--prototype-set", action="store_true",
                        help=f"the prototype set instead: {len(PROTOTYPE_SET)} images of every type (ignores --count/--variant)")
    parser.add_argument("--out", type=Path, default=Path("data/generated"), help="output folder (git-ignored)")
    args = parser.parse_args()

    if args.prototype_set:
        generate_prototype_set(args.out)
        print(f"wrote the prototype set ({len(PROTOTYPE_SET)} images with label files) to {args.out}")
        return

    seeds = list(range(args.first_seed, args.first_seed + args.count))
    generate_many(seeds, args.out, args.variant)
    print(f"wrote {len(seeds)} {args.variant} images with label files to {args.out}")


if __name__ == "__main__":
    main()
