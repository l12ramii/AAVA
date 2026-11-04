"""Entrena la cabeza de embedding con triplet o ArcFace sobre características precalculadas.

Ambas pérdidas ven EXACTAMENTE los mismos lotes P×K (misma semilla) y la misma cabeza: lo único
que cambia es la pérdida. best.pt = época con menor FNMR de validación a FMR = 1 %. Test no se usa aquí.
"""
import argparse
import hashlib
import platform
import time
from pathlib import Path

import torch

from src.data import FeatureBank, PKSampler, gallery_probe_split
from src.engine import atomic_torch_save, build, seed_everything, train_epoch, validate, write_json
from src.visualization import plot_history


def code_hash():
    root = Path(__file__).resolve().parent
    files = [root / "train.py", *sorted((root / "src").glob("*.py"))]
    return hashlib.sha256(b"".join(p.name.encode() + p.read_bytes() for p in files)).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loss", choices=["triplet", "arcface"], required=True)
    parser.add_argument("--features", default="features/dinov2_vits14_224.pt")
    parser.add_argument("--manifest", default="splits/default.json")
    parser.add_argument("--out", required=True)
    # triplet
    parser.add_argument("--margin", type=float, default=0.2, help="Triplet: margen α sobre distancias al cuadrado (FaceNet: 0.2)")
    # ArcFace
    parser.add_argument("--scale", type=float, default=16.0, help="ArcFace: s")
    parser.add_argument("--arc-margin", type=float, default=0.5, help="ArcFace: m en radianes")
    # comunes
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=512, help="0 = cabeza lineal")
    parser.add_argument("--p", type=int, default=16, help="Identidades por lote")
    parser.add_argument("--k", type=int, default=4, help="Imágenes por identidad en el lote")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.p, args.k, args.embedding_dim) <= 0 or args.lr <= 0 or args.hidden < 0:
        parser.error("Valores positivos requeridos.")
    out = Path(args.out)
    if out.exists() and any(out.iterdir()) and not args.overwrite:
        parser.error("Carpeta no vacía: usa otra o --overwrite.")
    seed_everything(args.seed)
    torch.set_num_threads(4)
    bank = FeatureBank(args.features, args.manifest)
    _, features, flipped, labels, names = bank.split("train")
    val_ids, val_features, _, val_labels, _ = bank.split("val")
    val_gallery, val_probes = gallery_probe_split(val_ids)
    config = {**vars(args), "in_dim": bank.dim, "num_classes": len(names), "train_images": len(labels),
              "extractor": bank.record["config"], "python": platform.python_version(),
              "torch": str(torch.__version__), "training_code_sha256": code_hash()}
    head, criterion = build(config, bank.dim, len(names))
    parameters = list(head.parameters()) + (list(criterion.parameters()) if criterion is not None else [])
    config["trainable_parameters"] = sum(p.numel() for p in parameters)
    config["head_parameters"] = sum(p.numel() for p in head.parameters())
    optimizer = torch.optim.Adam(parameters, lr=args.lr, weight_decay=args.weight_decay)
    generator = torch.Generator().manual_seed(args.seed)
    sampler = PKSampler(labels, args.p, args.k, generator)
    write_json(out / "config.json", config)
    epoch0 = {"epoch": 0, "val": validate(head, val_features, val_labels, val_gallery, val_probes)}
    print(f"{args.loss}: {len(labels)} imágenes, {len(names)} identidades train, {len(sampler)} lotes/época, "
          f"val FNMR@FMR1% sin entrenar={epoch0['val']['fnmr@fmr=0.01']:.4f}", flush=True)
    history, best = [], None
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        train = train_epoch(head, criterion, sampler, features, flipped, labels, optimizer, config, generator)
        val = validate(head, val_features, val_labels, val_gallery, val_probes)
        history.append({"epoch": epoch, "train": train, "val": val, "seconds": time.perf_counter() - start})
        if best is None or val["fnmr@fmr=0.01"] < best["validation"]["fnmr@fmr=0.01"]:
            best = {"schema": 1, "in_dim": bank.dim, "config": config, "epoch": epoch, "validation": val,
                    "manifest_sha256": bank.record["manifest_sha256"], "class_names": names,
                    "head": {k: v.detach().clone() for k, v in head.state_dict().items()},
                    "criterion": ({k: v.detach().clone() for k, v in criterion.state_dict().items()}
                                  if criterion is not None else None)}
        extra = (f"activos={train['active']:.3f}" if args.loss == "triplet"
                 else f"acc={train['accuracy']:.3f} θ_c={train['mean_target_angle_deg']:.1f}°")
        print(f"Época {epoch:3d} | loss={train['loss']:.4f} {extra} | val FNMR@FMR1%={val['fnmr@fmr=0.01']:.4f} "
              f"rango-1={val['rank1']:.3f} cos misma/distinta={val['mean_same']:.2f}/{val['mean_diff']:.2f} | {history[-1]['seconds']:.1f}s", flush=True)
    atomic_torch_save(best, out / "best.pt")
    write_json(out / "history.json", [epoch0] + history)
    plot_history(history, out / "curves.png")
    summary = {"selected_epoch": best["epoch"], "val": best["validation"], "epochs": args.epochs,
               "training_seconds": sum(r["seconds"] for r in history), "untrained_val": epoch0["val"]}
    write_json(out / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
