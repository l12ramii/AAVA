"""T1–T3: las dos pérdidas que compara la práctica (ver ENUNCIADO, secciones 2 y 3).

Triplet (FaceNet, Schroff et al. 2015): actúa sobre DISTANCIAS entre muestras del lote.
ArcFace (Deng et al. 2019): actúa sobre ÁNGULOS entre cada muestra y un vector por identidad.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


def squared_distances(embeddings):
    """T1: tabla D con la distancia al cuadrado entre cada pareja de fotos del lote.

    Entrada:
        embeddings: tensor N×E (una fila por foto, E = tamaño del embedding).
    Devuelve:
        D: tensor N×N con D[i, j] = ||embeddings[i] - embeddings[j]||²  (D[i, i] = 0).

    Ejemplo (embeddings de 1 dimensión): [[0.], [2.], [1.5], [4.]] → la fila 0 de D es [0, 4, 2.25, 16].
    Pista: torch.cdist(x, y) devuelve la distancia (sin elevar al cuadrado) entre cada fila de x y cada fila de y.
    """
    # TODO T1_DIST: Devuelve la tabla D de distancias AL CUADRADO (puedes usar torch.cdist y elevar al cuadrado).
    # Recibe: tensor N×E (una fila por foto).
    # Devuelve: tensor N×N con D[i, j] = ‖f_i − f_j‖² 
    # (distancia al cuadrado, como en FaceNet). La diagonal es 0.
    return torch.cdist(embeddings, embeddings) ** 2


def triplet_loss(embeddings, labels, margin=0.2):
    """T2: triplet loss de FaceNet con minado batch-hard.

    Entradas:
        embeddings: tensor N×E con los embeddings del lote.
        labels: tensor N con el número de persona de cada foto.
        margin: el margen α del enunciado.
    Devuelve una pareja (loss, stats):
        loss: tensor con un único número, la media de ℓ sobre las anclas válidas.
        stats: diccionario {"active": fracción de anclas válidas con ℓ > 0}, como float de Python.
    Si ninguna ancla es válida, lanza ValueError.

    Pasos sugeridos:
        1. D = squared_distances(embeddings).
        2. Para cada foto a del lote (el ancla):
           - positivos: fotos con la misma etiqueta que a, sin contar a misma.
           - negativos: fotos con distinta etiqueta.
           - si no tiene positivos o no tiene negativos, se salta (no es un ancla válida).
           - d_pos = la MAYOR distancia de D[a] entre sus positivos.
           - d_neg = la MENOR distancia de D[a] entre sus negativos.
           - ℓ = max(0, d_pos - d_neg + margin)   (torch.clamp(..., min=0)).
        3. Junta las ℓ con torch.stack, haz la media y calcula la fracción con ℓ > 0.
    """
    distances = squared_distances(embeddings)
    # TODO T2_HARD: Sigue los pasos del docstring: bucle sobre las anclas, positivo más lejano, negativo más cercano, ℓ, media y fracción activa.
    # ℓ = max(0, d²(a, p) − d²(a, n) + margin)
    N = len(embeddings)
    losses = []
    for a in range(N):
        pos = (labels == labels[a])
        pos[a] = False
        neg = (labels != labels[a])
        if not neg.any() or not pos.any():
            continue
        d_pos = distances[a][pos].max()
        d_neg = distances[a][neg].min()

        loss_a = torch.clamp(d_pos - d_neg + margin, min=0)
        losses.append(loss_a)
    if len(losses) == 0:
        raise ValueError("No hay ancla válida. \n")
    losses_tensor = torch.stack(losses)
    loss = losses_tensor.mean()
    activa = 0
    for l in losses_tensor:
        if l > 0.0:
            activa+=1
    fraccion_activas = activa / len(losses)
    return (loss, {"active": float(fraccion_activas)})

class ArcFaceHead(nn.Module):
    """T3: clasificador con margen angular aditivo (ArcFace).

    W tiene una fila W_j (el representante) por cada persona de train.
    self.cosine(embeddings) devuelve la tabla B×C con cos θ_j entre cada foto y cada representante.

    forward(embeddings, labels):
        embeddings: tensor B×E. labels: tensor B con la persona correcta c de cada foto (o None).
        Devuelve las puntuaciones (logits), un tensor B×C:
            s·cos θ_j          para todas las personas j que no son la correcta,
            s·cos(θ_c + m)     para la persona correcta c de cada foto.
        Con labels=None devuelve s·cos θ_j para todas (sin margen).
        La entropía cruzada NO se calcula aquí: la aplica el entrenamiento con F.cross_entropy.
    """
    def __init__(self, embedding_dim, num_classes, scale=16.0, margin=0.5):
        super().__init__()
        if scale <= 0 or not 0 <= margin < math.pi / 2:
            raise ValueError("scale > 0 y 0 <= margin < π/2.")
        self.scale = float(scale)    # s
        self.margin = float(margin)  # m
        self.weight = nn.Parameter(torch.empty(num_classes, embedding_dim))  # W
        nn.init.xavier_uniform_(self.weight)

    def cosine(self, embeddings):
        """Tabla B×C con cos θ_j (embeddings y W normalizados, recortado a (-1, 1))."""
        cos = F.linear(F.normalize(embeddings, dim=1), F.normalize(self.weight, dim=1))
        return cos.clamp(-1 + 1e-7, 1 - 1e-7)

    def forward(self, embeddings, labels=None):
        """Pasos sugeridos (ver ENUNCIADO, sección 3, «Qué implementas»):
        1. cos = self.cosine(embeddings) y logits = cos.clone() (una copia para modificarla).
        2. Para cada foto i, con c = labels[i]:
           - cos_c = cos[i, c] y sin_c = sqrt(max(0, 1 - cos_c²)).
           - si cos_c > cos(π - m):  logits[i, c] = cos_c·cos(m) - sin_c·sin(m)   (= cos(θ_c + m))
             si no:                  logits[i, c] = cos_c - m·sin(m)              (caso límite)
        3. Devuelve self.scale * logits.
        """
        cos = self.cosine(embeddings)
        if labels is None:
            return self.scale * cos
        # TODO T3_ARCFACE: Sigue los pasos del docstring de forward: 
        # copia de cos, bucle sobre las fotos cambiando solo la columna de la 
        # persona correcta, y multiplica por s.
        # Recibe: embeddings B×E y la persona correcta c de cada foto (o None).
        # Devuelve: logits B×C. En cada fila, s·cos θ_j en todas las columnas 
        # salvo en la de c, donde va s·cos(θ_c + m). 
        # Si θ_c + m > π (equivale a cos θ_c ≤ cos(π − m)) se usa s·(cos θ_c − m·sin m).
        # labels=None devuelve s·cos θ_j en todas (resuelto).
        logits = cos.clone()
        cos_m = math.cos(self.margin)
        sin_m = math.sin(self.margin)
        umbral = math.cos(math.pi - self.margin)
        B = len(embeddings)
        for i in range(B):
            c = labels[i]
            cos_c = cos[i,c]
            sin_c = torch.sqrt(torch.clamp(1.0 - cos_c ** 2, min=0.0))
            if cos_c > umbral:
                logits[i,c] = cos_c * cos_m - sin_c * sin_m
            else:
                logits[i,c] = cos_c - self.margin * sin_m
        return self.scale * logits
        
