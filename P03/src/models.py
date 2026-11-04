"""Extractor congelado (proporcionado) y cabeza de embedding (proporcionada).

La práctica NO trata de diseñar el extractor: se usa una red preentrenada congelada y se aprende
solo una cabeza pequeña sobre sus características. Lo que cambia entre experimentos es la pérdida.

Extractor por defecto: DINOv2 ViT-S/14 (Oquab et al., 2023), entrenado sin etiquetas sobre imágenes
genéricas (no específicamente caras). Devuelve 384 números por imagen (el token CLS).
Las ResNet de ImageNet se dejan como alternativa: con ellas entrenar la cabeza apenas mejora al extractor.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models

# nombre: dimensión de la salida
BACKBONES = {"dinov2_vits14": 384, "resnet18": 512, "resnet50": 2048}


class FrozenBackbone(nn.Module):
    """Imagen B×3×H×W normalizada con la media/desviación de ImageNet -> vector B×D. Pesos congelados.

    dinov2_vits14: se descarga con torch.hub la primera vez (≈85 MB, necesita internet).
    H y W deben ser múltiplos de 14. resnet*: pesos ImageNet de torchvision, media global del mapa final.
    """
    def __init__(self, name="dinov2_vits14", pretrained=True):
        super().__init__()
        if name not in BACKBONES:
            raise ValueError(f"Extractor desconocido, usa uno de {sorted(BACKBONES)}")
        self.name, self.dim = name, BACKBONES[name]
        if name == "dinov2_vits14":
            self.net = torch.hub.load("facebookresearch/dinov2", name, pretrained=pretrained, trust_repo=True)
        else:
            weights = {"resnet18": models.ResNet18_Weights.IMAGENET1K_V1,
                       "resnet50": models.ResNet50_Weights.IMAGENET1K_V2}[name]
            net = getattr(models, name)(weights=weights if pretrained else None)
            net.fc = nn.Identity()
            self.net = net
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)  # siempre en modo evaluación

    @torch.no_grad()
    def forward(self, x):
        return self.net(x)


class EmbeddingHead(nn.Module):
    """Características D -> embedding de norma 1.

    hidden>0: Linear(D,hidden)-BN-ReLU-Linear(hidden,dim)-BN y con hidden=0: Linear(D,dim)-BN.
    La BatchNorm final centra el embedding: sin ella todos los embeddings pueden empezar casi iguales
    (comparten una componente común) y la triplet loss con distancias al cuadrado puede quedarse
    atascada en ese colapso (pérdida = α, fracción activa = 1).
    La salida SIEMPRE está L2-normalizada: distancias y similitudes coseno son equivalentes
    (||a-b||² = 2 - 2·cos(a,b)).
    """
    def __init__(self, in_dim, dim=128, hidden=512):
        super().__init__()
        if hidden:
            self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden),
                                     nn.ReLU(inplace=True), nn.Linear(hidden, dim), nn.BatchNorm1d(dim))
        else:
            self.net = nn.Sequential(nn.Linear(in_dim, dim), nn.BatchNorm1d(dim))

    def forward(self, features):
        return F.normalize(self.net(features), dim=1)
