"""Infraestructura proporcionada: bucle de entrenamiento sobre características, embeddings y checkpoints."""
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .losses import ArcFaceHead, triplet_loss
from .metrics import all_pairs, fmr_fnmr, identification, threshold_at_fmr
from .models import EmbeddingHead


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def atomic_torch_save(record, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(record, temporary)
    os.replace(temporary, path)


@torch.no_grad()
def embed(head, features, batch_size=1024):
    """Embeddings normalizados de una matriz de características (sin gradiente, modo evaluación)."""
    if head is None:  # baseline: características del extractor, solo normalizadas
        return F.normalize(features, dim=1)
    head.eval()
    return torch.cat([head(features[i:i + batch_size]) for i in range(0, len(features), batch_size)])


def train_epoch(head, criterion, sampler, features, flipped, labels, optimizer, config, generator):
    """Una época. criterion: ArcFaceHead (loss='arcface') o None (loss='triplet').
    Flip horizontal con p=.5 por muestra eligiendo la característica precalculada volteada."""
    head.train()
    if criterion is not None:
        criterion.train()
    total, active, correct, seen = 0.0, 0.0, 0, 0
    for batch in sampler:
        batch = torch.tensor(batch)
        use_flip = torch.rand(len(batch), generator=generator) < 0.5
        x = torch.where(use_flip[:, None], flipped[batch], features[batch])
        y = labels[batch]
        embeddings = head(x)
        if config["loss"] == "triplet":
            loss, stats = triplet_loss(embeddings, y, config["margin"])
            active += stats["active"] * len(batch)
        else:
            logits = criterion(embeddings, y)
            loss = F.cross_entropy(logits, y)
            with torch.no_grad():
                cos = criterion.cosine(embeddings)
                correct += int((cos.argmax(1) == y).sum())
                # ángulo medio entre cada muestra y el vector de SU identidad
                active += float(torch.rad2deg(torch.acos(cos.gather(1, y[:, None]))).sum())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(batch)
        seen += len(batch)
    record = {"loss": total / seen}
    if config["loss"] == "triplet":
        record["active"] = active / seen
    else:
        record["accuracy"] = correct / seen
        record["mean_target_angle_deg"] = active / seen
    return record


def validate(head, features, labels, gallery, probes, fmr=1e-2):
    """Medidas de validación de una época: FNMR con el τ que da FMR = fmr, rango-1 y cosenos medios."""
    embeddings = embed(head, features)
    scores, same = all_pairs(embeddings, labels)
    tau = threshold_at_fmr(scores, same, fmr)
    _, fnmr = fmr_fnmr(scores, same, tau)
    cmc = identification(embeddings, labels, gallery, probes, max_rank=1)[0]
    return {f"fnmr@fmr={fmr:g}": fnmr, "rank1": float(cmc[0]),
            "mean_same": float(scores[same].mean()), "mean_diff": float(scores[~same].mean())}


def build(config, in_dim, num_classes):
    torch.manual_seed(config["seed"])
    head = EmbeddingHead(in_dim, config["embedding_dim"], config["hidden"])
    criterion = None
    if config["loss"] == "arcface":
        criterion = ArcFaceHead(config["embedding_dim"], num_classes, config["scale"], config["arc_margin"])
    return head, criterion


def load_head(path):
    record = torch.load(path, map_location="cpu", weights_only=True)
    if record.get("schema") != 1:
        raise ValueError("Checkpoint incompatible.")
    config = record["config"]
    head = EmbeddingHead(record["in_dim"], config["embedding_dim"], config["hidden"])
    head.load_state_dict(record["head"])
    return head.eval(), record


def timed(fn, *args, **kwargs):
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, time.perf_counter() - start
