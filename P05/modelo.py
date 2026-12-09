"""Denoiser proporcionado: U-Net pequeña con dos escalas y tiempo sinusoidal."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class Bloque(nn.Module):
    def __init__(self, entrada, salida):
        super().__init__()
        self.conv1 = nn.Conv2d(entrada, salida, 3, padding=1)
        self.norm1 = nn.GroupNorm(4, salida)
        self.time = nn.Linear(64, salida)
        self.conv2 = nn.Conv2d(salida, salida, 3, padding=1)
        self.norm2 = nn.GroupNorm(4, salida)
        self.skip = nn.Conv2d(entrada, salida, 1)

    def forward(self, x, tiempo):
        h = F.silu(self.norm1(self.conv1(x)))
        h = h + self.time(tiempo)[:, :, None, None]
        return F.silu(self.norm2(self.conv2(h)) + self.skip(x))


class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.time = nn.Sequential(nn.Linear(32, 64), nn.SiLU(), nn.Linear(64, 64))
        self.enc1 = Bloque(1, 16)
        self.enc2 = Bloque(16, 32)
        self.mid = Bloque(32, 64)
        self.dec2 = Bloque(96, 32)
        self.dec1 = Bloque(48, 16)
        self.out = nn.Conv2d(16, 1, 1)

    def forward(self, x, t):
        freq = torch.exp(torch.arange(16, device=x.device) * (-math.log(10000) / 15))
        phase = t.float()[:, None] * freq[None, :]
        tiempo = self.time(torch.cat([phase.sin(), phase.cos()], dim=1))
        a = self.enc1(x, tiempo)
        b = self.enc2(F.avg_pool2d(a, 2), tiempo)
        c = self.mid(F.avg_pool2d(b, 2), tiempo)
        d = self.dec2(torch.cat([F.interpolate(c, size=b.shape[-2:], mode='nearest'), b], 1), tiempo)
        e = self.dec1(torch.cat([F.interpolate(d, size=a.shape[-2:], mode='nearest'), a], 1), tiempo)
        return self.out(e)
