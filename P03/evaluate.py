"""Compara modelos en verificación 1:1 e identificación 1:N.

τ se fija SIEMPRE en validación (FMR objetivo) y se aplica sin cambios a la partición evaluada.
El baseline 'extractor' usa las características del extractor sin cabeza (solo normalizadas).
Uso: python evaluate.py --models triplet=results/triplet/best.pt arcface=results/arcface/best.pt --split val
"""
import argparse
import csv
from pathlib import Path


from src.data import FeatureBank, gallery_probe_split
from src.engine import embed, load_head, write_json
from src.metrics import all_pairs, fmr_fnmr, identification, threshold_at_fmr
from src.visualization import cmc_figure, det_figure, histogram_figure


def parse_models(items):
    models = {}
    for item in items:
        name, _, path = item.partition("=")
        if not name or not path or name in models or name == "extractor":
            raise ValueError(f"Formato nombre=ruta y nombres únicos (no 'extractor'): {item}")
        models[name] = path
    return models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="*", default=[], metavar="NOMBRE=best.pt")
    parser.add_argument("--features", default="features/dinov2_vits14_224.pt")
    parser.add_argument("--manifest", default="splits/default.json")
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--fmr", type=float, default=1e-2, help="FMR objetivo para fijar τ en validación")
    parser.add_argument("--no-baseline", action="store_true")
    parser.add_argument("--out", default=None, help="Por defecto results/eval_<split>")
    args = parser.parse_args()
    bank = FeatureBank(args.features, args.manifest)
    heads = {} if args.no_baseline else {"extractor": None}
    for name, path in parse_models(args.models).items():
        head, record = load_head(path)
        if record["manifest_sha256"] != bank.record["manifest_sha256"] or record["config"]["extractor"] != bank.record["config"]:
            parser.error(f"{name}: entrenado con otro manifiesto o con otras características.")
        heads[name] = head
    if not heads:
        parser.error("No hay modelos que evaluar.")
    out = Path(args.out or f"results/eval_{args.split}")
    out.mkdir(parents=True, exist_ok=True)
    _, val_x, _, val_y, _ = bank.split("val")
    ids, x, _, y, names = bank.split(args.split)
    gallery, probes = gallery_probe_split(ids)
    rows, curves, taus, cmcs, per_probe = [], {}, {}, {}, []
    for name, head in heads.items():
        # 1. τ se elige en VALIDACIÓN: el menor τ con FMR <= objetivo.
        val_scores, val_same = all_pairs(embed(head, val_x), val_y)
        tau = threshold_at_fmr(val_scores, val_same, args.fmr)
        # 2. Ese mismo τ se aplica a la partición evaluada (verificación 1:1).
        embeddings = embed(head, x)
        scores, same = all_pairs(embeddings, y)
        fmr, fnmr = fmr_fnmr(scores, same, tau)
        # 3. Identificación 1:N: galería (una foto por persona) frente a probes.
        cmc, ranks, similarity, template_labels = identification(embeddings, y, gallery, probes, max_rank=20)
        rows.append({"modelo": name, "particion": args.split, "tau": tau, "FMR": fmr, "FNMR": fnmr,
                     "rango1": float(cmc[0]), "pares_misma": int(same.sum()), "pares_distintas": int((~same).sum()),
                     "galeria": len(gallery), "probes": len(probes)})
        curves[name], taus[name], cmcs[name] = (scores, same), tau, cmc
        best = similarity.argmax(1)
        for row, p in enumerate(probes):
            correct = int((template_labels == y[p]).nonzero()[0, 0])
            top = int(best[row])
            per_probe.append({"modelo": name, "probe": ids[p], "persona": names[y[p]], "rango": int(ranks[row]),
                              "cos_correcta": float(similarity[row, correct]),
                              "top1_persona": names[template_labels[top]], "top1_cos": float(similarity[row, top])})
    for filename, table in (("comparison.csv", rows), ("per_probe.csv", per_probe)):
        with (out / filename).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    write_json(out / "metrics.json", {"split": args.split, "fmr_target": args.fmr, "features": args.features,
                                     "extractor": bank.record["config"], "models": rows,
                                     "checkpoints": parse_models(args.models)})
    title = f"{args.split}: {len(set(y.tolist()))} identidades, {len(ids)} imágenes"
    det_figure(curves, taus, out / "det.png", "DET · " + title)
    histogram_figure(curves, taus, out / "histograms.png", title + f" · τ fijado en val a FMR={args.fmr:g}")
    cmc_figure(cmcs, out / "cmc.png", "CMC · " + title)
    for row in rows:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})


if __name__ == "__main__":
    main()
