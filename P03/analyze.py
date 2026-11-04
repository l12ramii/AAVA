"""Análisis cualitativo: recuperación top-k de probes elegidos y proyección 2D (t-SNE) de embeddings.

Ejemplos:
  python analyze.py --models triplet=... arcface=... --split test --probes George_W_Bush_0012 ...
  python analyze.py --models triplet=... arcface=... --split val --identities 10
"""
import argparse
from collections import Counter
from pathlib import Path

import torch
from sklearn.manifold import TSNE

from evaluate import parse_models
from src.data import FeatureBank, gallery_probe_split, identity_of, load_face
from src.engine import embed, load_head, write_json
from src.metrics import enroll, probe_rank
from src.visualization import embedding_figure, retrieval_figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", required=True, metavar="NOMBRE=best.pt")
    parser.add_argument("--data", default="data")
    parser.add_argument("--features", default="features/dinov2_vits14_224.pt")
    parser.add_argument("--manifest", default="splits/default.json")
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--probes", nargs="*", default=[], help="IDs de probes a mostrar (elige tras per_probe.csv)")
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--identities", type=int, default=10, help="Identidades con más imágenes en la proyección 2D")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    bank = FeatureBank(args.features, args.manifest)
    ids, x, _, y, names = bank.split(args.split)
    heads = {"extractor": None}
    for name, path in parse_models(args.models).items():
        heads[name] = load_head(path)[0]
    out = Path(args.out or f"results/analysis_{args.split}")
    out.mkdir(parents=True, exist_ok=True)
    embeddings = {name: embed(head, x) for name, head in heads.items()}

    # Proyección 2D de las identidades más frecuentes (t-SNE con semilla fija, solo para visualizar).
    counts = Counter(y.tolist())
    chosen = sorted(c for c, _ in sorted(counts.items(), key=lambda t: (-t[1], t[0]))[:args.identities])
    mask = torch.isin(y, torch.tensor(chosen))
    projections = {}
    for name, e in embeddings.items():
        sub = e[mask].numpy()
        projections[name] = TSNE(2, perplexity=min(15, len(sub) - 1), init="pca", random_state=0).fit_transform(sub)
    embedding_figure(projections, y[mask].numpy(), names, out / "embeddings_2d.png",
                     f"t-SNE ({args.split}): {len(chosen)} identidades, mismo color = misma persona")

    if args.probes:
        gallery, probes = gallery_probe_split(ids)
        position = {i: k for k, i in enumerate(ids)}
        missing = [p for p in args.probes if p not in position or position[p] in gallery]
        if missing:
            parser.error(f"No son probes de {args.split}: {missing}")
        faces, report = {}, []
        for name, e in embeddings.items():
            templates, template_labels = enroll(e[gallery], y[gallery])
            gallery_ids = {int(y[g]): ids[g] for g in gallery}
            rows = []
            for probe in args.probes:
                scores = templates @ e[position[probe]]
                top = scores.argsort(descending=True)[:args.top]
                matches = [(gallery_ids[int(template_labels[t])], float(scores[t]),
                            identity_of(gallery_ids[int(template_labels[t])]) == identity_of(probe)) for t in top]
                correct = int((template_labels == y[position[probe]]).nonzero()[0, 0])
                rank = probe_rank(scores, correct)
                rows.append((probe, rank, matches))
                report.append({"model": name, "probe": probe, "rank": rank, "top": matches})
                for i in [probe] + [m[0] for m in matches]:
                    faces.setdefault(i, load_face(args.data, i))
            retrieval_figure(faces, rows, out / f"retrieval_{name}.png", f"{name}: top-{args.top} en la galería ({args.split})")
        write_json(out / "retrieval.json", report)
    print("Figuras en", out)


if __name__ == "__main__":
    main()
