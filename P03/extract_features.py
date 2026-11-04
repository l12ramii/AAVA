"""Extrae UNA VEZ las características del extractor congelado (original y volteada) para todo el manifiesto.

Después, todos los entrenamientos trabajan sobre este fichero: segundos por época en CPU.
Cambiar --backbone o --size crea otro fichero. No mezcles ficheros en una misma comparación.
"""
import argparse
import time
from pathlib import Path

import torch
import torchvision
from torch.utils.data import DataLoader

from src.data import CROP_BOX, FaceImages, manifest_digest, read_manifest
from src.engine import atomic_torch_save
from src.models import BACKBONES, FrozenBackbone


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data")
    parser.add_argument("--manifest", default="splits/default.json")
    parser.add_argument("--backbone", choices=sorted(BACKBONES), default="dinov2_vits14")
    parser.add_argument("--size", type=int, default=224, help="Lado de la imagen tras el recorte (múltiplo de 14 con DINOv2)")
    parser.add_argument("--out", default=None, help="Por defecto features/<backbone>_<size>.pt")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--no-pretrained", action="store_true", help=argparse.SUPPRESS)  # solo para pruebas
    args = parser.parse_args()
    if args.size < 32:
        parser.error("--size >= 32")
    if args.backbone.startswith("dinov2") and args.size % 14:
        parser.error("Con DINOv2 --size debe ser múltiplo de 14 (por ejemplo 224).")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    torch.set_num_threads(args.threads)
    out = Path(args.out or f"features/{args.backbone}_{args.size}.pt")
    manifest = read_manifest(args.manifest)
    ids = manifest["train"] + manifest["val"] + manifest["test"]
    model = FrozenBackbone(args.backbone, pretrained=not args.no_pretrained).to(device)
    loader = DataLoader(FaceImages(args.data, ids, args.size), batch_size=args.batch_size, num_workers=2)
    features, flipped, start = [], [], time.perf_counter()
    with torch.inference_mode():
        for step, (x, xf) in enumerate(loader, start=1):
            features.append(model(x.to(device)).float().cpu().half())
            flipped.append(model(xf.to(device)).cpu().half())
            if step == 1 or step % 20 == 0 or step == len(loader):
                print(f"{step}/{len(loader)} lotes | {time.perf_counter() - start:.1f}s", flush=True)
    record = {"schema": 1, "ids": ids, "features": torch.cat(features), "flipped": torch.cat(flipped),
              "manifest_sha256": manifest_digest(manifest),
              "config": {"backbone": args.backbone, "size": args.size, "crop_box": list(CROP_BOX),
                         "pretrained": not args.no_pretrained, "dim": model.dim, "device": device,
                         "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
                         "seconds": time.perf_counter() - start}}
    atomic_torch_save(record, out)
    print(f"Guardado {out}: {len(ids)} imágenes × {model.dim} dimensiones (+ volteadas).")


if __name__ == "__main__":
    main()
