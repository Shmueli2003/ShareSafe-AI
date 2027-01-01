"""Generate synthetic order screenshots.

python -m sharesafe.generator --count 5 --variant id_clue --out data/generated
python -m sharesafe.generator --prototype-set --out data/prototype
python -m sharesafe.generator --layout b --layout-set --first-seed 300 --out data/layout_b
python -m sharesafe.generator --delivery-set --first-seed 500 --out data/delivery
"""

from __future__ import annotations

import argparse
from pathlib import Path

from sharesafe.generator.build import (LAYOUTS, PROTOTYPE_SET, delivery_set, generate_delivery_set,
                                       generate_layout_set, generate_many, generate_prototype_set, layout_set)
from sharesafe.generator.clues import VARIANTS


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate fake order-confirmation screenshots with label files.")
    parser.add_argument("--count", type=int, default=5, help="number of images")
    parser.add_argument("--first-seed", type=int, default=1, help="seed of the first image (the image number)")
    parser.add_argument("--variant", choices=VARIANTS, default="clean", help="screenshot type (clue or control)")
    parser.add_argument("--prototype-set", action="store_true",
                        help=f"the prototype set instead: {len(PROTOTYPE_SET)} images of every type, in layout a (ignores --count/--variant/--layout)")
    parser.add_argument("--layout", choices=sorted(LAYOUTS), default="a",
                        help="layout of the order confirmation (a: the first one; b, c: other orders and wordings)")
    parser.add_argument("--layout-set", action="store_true",
                        help=f"{len(layout_set(0))} images of every type in --layout, from --first-seed (ignores --count/--variant)")
    parser.add_argument("--delivery-set", action="store_true",
                        help=f"{len(delivery_set(0))} delivery updates of every type, from --first-seed (ignores --count/--variant/--layout)")
    parser.add_argument("--out", type=Path, default=Path("data/generated"), help="output folder (git-ignored)")
    args = parser.parse_args()

    if args.prototype_set:
        generate_prototype_set(args.out)
        print(f"wrote the prototype set ({len(PROTOTYPE_SET)} images with label files) to {args.out}")
        return

    if args.delivery_set:
        generate_delivery_set(args.out, args.first_seed)
        print(f"wrote {len(delivery_set(0))} delivery updates with label files to {args.out}")
        return

    template = LAYOUTS[args.layout]
    if args.layout_set:
        generate_layout_set(args.out, template, args.first_seed)
        print(f"wrote {len(layout_set(0))} images in layout {args.layout} with label files to {args.out}")
        return

    seeds = list(range(args.first_seed, args.first_seed + args.count))
    generate_many(seeds, args.out, args.variant, template)
    print(f"wrote {len(seeds)} {args.variant} images in layout {args.layout} with label files to {args.out}")


if __name__ == "__main__":
    main()
