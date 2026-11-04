"""Descarga LFW-funneled y crea el manifiesto fijo con identidades disjuntas train/val/test."""
import argparse
from collections import Counter

from src.data import download_lfw, identity_of, make_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data")
    parser.add_argument("--output", default="splits/default.json")
    parser.add_argument("--persons", nargs=2, type=int, default=[200, 300], metavar=("VAL", "TEST"),
                        help="Identidades de validación y test")
    parser.add_argument("--max-train-persons", type=int, default=None, help="Perfil reducido: limita identidades de train")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.download:
        download_lfw(args.data)
    result = make_manifest(args.data, args.output, tuple(args.persons), args.seed,
                           max_train_persons=args.max_train_persons)
    for split in ("train", "val", "test"):
        counts = Counter(identity_of(i) for i in result[split])
        print(f"{split}: {len(result[split])} imágenes, {len(counts)} identidades, "
              f"imágenes/identidad min={min(counts.values())} max={max(counts.values())}")


if __name__ == "__main__":
    main()
