"""Figuras proporcionadas (matplotlib sin interfaz)."""
import numpy as np
import torch
from matplotlib.figure import Figure

from .metrics import error_rate_curves


def plot_history(history, output):
    fig = Figure(figsize=(13, 3.6))
    axes = fig.subplots(1, 3)
    epochs = [r["epoch"] for r in history]
    axes[0].plot(epochs, [r["train"]["loss"] for r in history])
    axes[0].set_title("Pérdida de entrenamiento")
    key = "active" if "active" in history[0]["train"] else "mean_target_angle_deg"
    axes[1].plot(epochs, [r["train"][key] for r in history])
    axes[1].set_title({"active": "Fracción activa (l>0)", "mean_target_angle_deg": "Ángulo medio a su W_c (°)"}[key])
    axes[2].plot(epochs, [r["val"]["fnmr@fmr=0.01"] for r in history])
    axes[2].set_title("FNMR val a FMR = 1 % (menor es mejor)")
    for ax in axes:
        ax.set_xlabel("Época")
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(output, dpi=150)


def _probit(p):
    p = torch.as_tensor(np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1 - 1e-5))
    return torch.special.ndtri(p).numpy()


def det_figure(curves, taus, output, title):
    """Curva DET: FNMR frente a FMR para todos los umbrales, ejes en escala normal.

    curves: {nombre: (scores, same)}. taus: {nombre: τ fijado en validación}, se marca con un punto.
    Cuanto más abajo y a la izquierda, mejor (menos errores de los dos tipos).
    """
    fig = Figure(figsize=(6, 5))
    det = fig.subplots()
    ticks = [1e-4, 1e-3, 1e-2, .05, .2, .5, .8, .95]
    for k, (name, (scores, same)) in enumerate(curves.items()):
        _, fmr, fnmr = error_rate_curves(scores, same)
        det.plot(_probit(fmr), _probit(fnmr), color=f"C{k}", label=name)
        if name in taus:
            point_fmr = np.mean(scores[~same] >= taus[name])
            point_fnmr = np.mean(scores[same] < taus[name])
            det.plot(_probit(point_fmr), _probit(point_fnmr), "o", color=f"C{k}", ms=6)
    det.axvline(_probit(1e-2), color="grey", ls=":", lw=1, label="FMR = 1 %")
    det.set_xticks(_probit(np.array(ticks)), [f"{t:g}" for t in ticks])
    det.set_yticks(_probit(np.array(ticks)), [f"{t:g}" for t in ticks])
    det.set(xlim=_probit(np.array([1e-4, .99])), ylim=_probit(np.array([1e-3, .99])),
            xlabel="FMR (personas distintas aceptadas)", ylabel="FNMR (misma persona rechazada)",
            title=title + "\npunto = τ fijado en validación")
    det.grid(alpha=.25)
    det.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(output, dpi=150)


def histogram_figure(curves, thresholds, output, title):
    """Distribución de los scores de pares de la misma persona y de personas distintas, con el τ de validación."""
    fig = Figure(figsize=(4.2 * len(curves), 3.6))
    axes = np.atleast_1d(fig.subplots(1, len(curves)))
    bins = np.linspace(-1, 1, 81)
    for ax, (name, (scores, same)) in zip(axes, curves.items()):
        ax.hist(scores[~same], bins=bins, density=True, alpha=.6, label="personas distintas")
        ax.hist(scores[same], bins=bins, density=True, alpha=.6, label="misma persona")
        if name in thresholds:
            ax.axvline(thresholds[name], color="k", ls="--", lw=1, label="τ (val)")
        ax.set(title=name, xlabel="similitud coseno")
        ax.legend(fontsize=7, loc="upper left")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output, dpi=150)


def cmc_figure(cmcs, output, title):
    fig = Figure(figsize=(5.5, 4))
    ax = fig.subplots()
    for name, curve in cmcs.items():
        ax.plot(np.arange(1, len(curve) + 1), curve, marker="o", ms=3, label=name)
    ax.set(xlabel="Rango k", ylabel="Tasa de identificación (rango <= k)", title=title, ylim=(0, 1))
    ax.grid(alpha=.25)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(output, dpi=150)


def retrieval_figure(faces, rows, output, title):
    """rows: lista de (id_probe, rango, [(id_galería, score, correcto), ...]). faces: id -> imagen PIL."""
    cols = 1 + max(len(r[2]) for r in rows)
    fig = Figure(figsize=(1.8 * cols, 2.1 * len(rows)))
    axes = np.atleast_2d(fig.subplots(len(rows), cols, squeeze=False))
    for r, (probe, rank, matches) in enumerate(rows):
        axes[r, 0].imshow(faces[probe])
        axes[r, 0].set_title(f"PROBE (rango {rank})\n{probe}", fontsize=6)
        for c, (gid, score, ok) in enumerate(matches, start=1):
            axes[r, c].imshow(faces[gid])
            axes[r, c].set_title(f"puesto {c} · cos {score:.2f}\n{gid}", fontsize=6, color="green" if ok else "red")
            for spine in axes[r, c].spines.values():
                spine.set(color="green" if ok else "red", lw=3)
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(title + "\nverde = misma persona que el probe, rojo = otra persona")
    fig.tight_layout()
    fig.savefig(output, dpi=150)


def embedding_figure(projections, labels, names, output, title):
    """projections: {modelo: N×2}. Mismo color = misma identidad."""
    fig = Figure(figsize=(4.4 * len(projections), 4.4))
    axes = np.atleast_1d(fig.subplots(1, len(projections)))
    labels = np.asarray(labels)
    for ax, (model, xy) in zip(axes, projections.items()):
        for k, c in enumerate(np.unique(labels)):
            pts = xy[labels == c]
            ax.scatter(pts[:, 0], pts[:, 1], s=18, color=f"C{k % 10}", marker="os^"[k // 10 % 3],
                       label=names[c] if model == list(projections)[0] else None)
        ax.set(title=model, xticks=[], yticks=[])
    axes[0].legend(fontsize=5, loc="upper right")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output, dpi=150)


def to_numpy(x):
    return x.numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
