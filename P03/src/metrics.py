"""T4 verificación 1:1 y T5 identificación 1:N (ENUNCIADO, sección 4).

El score de una pareja de fotos es su similitud coseno: cuanto MAYOR, más se parecen.
Regla de decisión: se acepta («son la misma persona») si score >= τ.
    FMR(τ)  = fracción de pares de personas DISTINTAS que se aceptan (falsos aciertos).
    FNMR(τ) = fracción de pares de la MISMA persona que se rechazan (falsos rechazos).
"""
import numpy as np
import torch
from torch.nn import functional as F


# ---------------------------------------------------------------------------------------------
# Infraestructura proporcionada
# ---------------------------------------------------------------------------------------------
def all_pairs(embeddings, labels):
    """Score coseno de TODAS las parejas de fotos (i < j).

    Devuelve dos arrays numpy de la misma longitud:
        scores: similitud coseno de cada pareja.
        same:   True si la pareja es de la misma persona, False si son personas distintas.
    """
    x = F.normalize(torch.as_tensor(embeddings, dtype=torch.float32), dim=1)
    labels = torch.as_tensor(labels)
    similarity = x @ x.T
    i, j = torch.triu_indices(len(x), len(x), offset=1)
    return similarity[i, j].double().numpy(), (labels[i] == labels[j]).numpy()


def _check(scores, same):
    scores = np.asarray(scores, dtype=np.float64)
    same = np.asarray(same, dtype=bool)
    if scores.shape != same.shape or scores.ndim != 1:
        raise ValueError("scores y same deben ser vectores de la misma longitud.")
    if same.all() or not same.any():
        raise ValueError("Hacen falta pares de la misma persona y pares de personas distintas.")
    return scores, same


# ---------------------------------------------------------------------------------------------
# T4 · FMR y FNMR para un umbral
# ---------------------------------------------------------------------------------------------
def fmr_fnmr(scores, same, tau):
    """T4: tasas de error de verificación para UN umbral τ.

    Entradas:
        scores: array numpy con el score de cada pareja.
        same:   array numpy de booleanos, True si la pareja es de la misma persona.
        tau:    el umbral (se acepta si score >= tau).
    Devuelve una pareja de floats (fmr, fnmr):
        fmr  = de los pares con same == False, fracción con score >= tau.
        fnmr = de los pares con same == True,  fracción con score <  tau.

    Ejemplo (ENUNCIADO, sección 4): scores [0.9, 0.8, 0.3, 0.6, 0.2, 0.1],
    same [True, True, True, False, False, False] y tau = 0.5 → (1/3, 1/3).
    Pista: scores[same] son los scores de la misma persona y scores[~same] los de personas distintas.
    np.mean de un array de booleanos da la fracción de True.
    """
    scores, same = _check(scores, same)
    # TODO T4_RATES: Calcula fmr y fnmr como dice el docstring y devuélvelos como float.
    raise NotImplementedError("T4_RATES: Calcula fmr y fnmr como dice el docstring y devuélvelos como float.")


# ---------------------------------------------------------------------------------------------
# Proporcionado: curvas y elección de τ (usan la misma definición que T4, pero para todos los τ a la vez)
# ---------------------------------------------------------------------------------------------
def error_rate_curves(scores, same):
    """FMR y FNMR para todos los umbrales en los que cambian (cada score distinto y +inf).

    Hace lo mismo que llamar a fmr_fnmr con cada umbral, pero de golpe (con cientos de miles de
    parejas un bucle sería muy lento). Devuelve tres arrays: (thresholds, fmr, fnmr).
    """
    scores, same = _check(scores, same)
    thresholds = np.append(np.unique(scores), np.inf)
    genuine = np.sort(scores[same])
    impostor = np.sort(scores[~same])
    fnmr = np.searchsorted(genuine, thresholds, side="left") / len(genuine)
    fmr = (len(impostor) - np.searchsorted(impostor, thresholds, side="left")) / len(impostor)
    return thresholds, fmr, fnmr


def threshold_at_fmr(scores, same, target):
    """El MENOR τ con FMR(τ) <= target (punto de operación). Es el que menos pares de la misma persona rechaza."""
    if not 0 <= target <= 1:
        raise ValueError("target debe estar en [0, 1].")
    thresholds, fmr, _ = error_rate_curves(scores, same)
    return float(thresholds[np.flatnonzero(fmr <= target)[0]])


# ---------------------------------------------------------------------------------------------
# T5 · Rango de un probe
# ---------------------------------------------------------------------------------------------
def probe_rank(scores, correct):
    """T5: posición de la persona correcta cuando la galería se ordena de mayor a menor score.

    Entradas:
        scores:  tensor 1D con el score del probe frente a cada persona de la galería.
        correct: posición (int) de la persona correcta dentro de scores.
    Devuelve un int:
        rango = 1 + nº de personas INCORRECTAS con score >= scores[correct].
    Los empates cuentan en contra (si una incorrecta empata con la correcta, se pone delante).

    Ejemplo (ENUNCIADO, sección 4): scores [0.5, 0.4, 0.6] y correct = 1 → rango 3.
    """
    scores = torch.as_tensor(scores, dtype=torch.float64)
    # TODO T5_RANK: Cuenta las personas incorrectas con score >= el de la correcta y suma 1. Devuelve un int.
    raise NotImplementedError("T5_RANK: Cuenta las personas incorrectas con score >= el de la correcta y suma 1. Devuelve un int.")


# ---------------------------------------------------------------------------------------------
# Proporcionado: enrolamiento, CMC e identificación
# ---------------------------------------------------------------------------------------------
def enroll(embeddings, labels):
    """Plantilla por persona = media de sus embeddings normalizados, normalizada otra vez.

    Devuelve (templates G×E de norma 1, template_labels con las etiquetas en orden ascendente).
    """
    embeddings = F.normalize(torch.as_tensor(embeddings, dtype=torch.float32), dim=1)
    labels = torch.as_tensor(labels, dtype=torch.long)
    template_labels = torch.unique(labels)
    templates = torch.stack([embeddings[labels == c].mean(0) for c in template_labels])
    return F.normalize(templates, dim=1), template_labels


def cmc_curve(similarity, probe_labels, gallery_labels, max_rank=10):
    """CMC. similarity: tabla P×G (probes × galería).

    Usa probe_rank (T5) para cada probe. Devuelve un array de longitud min(max_rank, G) con
    cmc[k-1] = fracción de probes con rango <= k. También devuelve la lista de rangos.
    """
    similarity = torch.as_tensor(similarity, dtype=torch.float64)
    gallery_labels = torch.as_tensor(gallery_labels).tolist()
    probe_labels = torch.as_tensor(probe_labels).tolist()
    if similarity.shape != (len(probe_labels), len(gallery_labels)) or len(set(gallery_labels)) != len(gallery_labels):
        raise ValueError("similarity debe ser P×G y la galería no puede repetir personas.")
    ranks = []
    for row, label in enumerate(probe_labels):
        if label not in gallery_labels:
            raise ValueError("Cada probe necesita su persona en la galería.")
        ranks.append(probe_rank(similarity[row], gallery_labels.index(label)))
    ranks = np.array(ranks)
    cmc = np.array([np.mean(ranks <= k) for k in range(1, min(max_rank, len(gallery_labels)) + 1)])
    return cmc, ranks


def identification(embeddings, labels, gallery_idx, probe_idx, max_rank=10):
    """Galería (una imagen por persona, enrolada) frente a probes.

    Devuelve (cmc, ranks, similarity P×G, template_labels).
    """
    embeddings = torch.as_tensor(embeddings, dtype=torch.float32)
    labels = torch.as_tensor(labels)
    templates, template_labels = enroll(embeddings[gallery_idx], labels[gallery_idx])
    probes = F.normalize(embeddings[probe_idx], dim=1)
    similarity = probes @ templates.T
    cmc, ranks = cmc_curve(similarity, labels[probe_idx], template_labels, max_rank)
    return cmc, ranks, similarity, template_labels
