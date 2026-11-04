import torch
from torch import nn
from torch.nn import functional as F
from .encoder import FrozenEncoder


class FCNLite(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.encoder = FrozenEncoder(pretrained)
        # TODO T1_INIT: Crea self.classifier: convolución 1x1 de 512 a 2 canales.
        self.classifier = nn.Conv2d(512, 2,kernel_size=1)

    def forward(self, x):
        # TODO T1_FORWARD: Encoder -> última escala -> classifier -> bilinear al tamaño de x. Devuelve logits.
        # encoder
        f1,f2,f3,f4 = self.encoder(x)
        # última entrada classifier
        tam = self.classifier(f4)
        # bilinear tamaño de x
        return F.interpolate(tam, size=x.shape[2:], mode="bilinear", align_corners=False)


class DecoderBlock(nn.Module):
    def __init__(self, deep_channels, skip_channels, out_channels):
        super().__init__()
        # TODO T2_INIT: Define self.refine: dos Conv3x3+ReLU; entrada deep_channels+skip_channels, salida out_channels.
        self.refine = nn.Sequential(
            nn.Conv2d(deep_channels+skip_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(True)
        )

    def forward(self, x, skip):
        # TODO T2_FORWARD: Interpola x al tamaño de skip, concatena por canales y aplica self.refine.
        x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.refine(x)

class SkipSegmenter(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.encoder = FrozenEncoder(pretrained)
        self.decode3 = DecoderBlock(512, 256, 128)
        self.decode2 = DecoderBlock(128, 128, 64)
        self.decode1 = DecoderBlock(64, 64, 32)
        self.classifier = nn.Conv2d(32, 2, 1)

    def forward(self, x):
        # TODO T3_FORWARD: Extrae f1..f4, encadena decode3/2/1 con sus skips y clasifica/restaura tamaño.
        f1,f2,f3,f4 = self.encoder(x)
        d3 = self.decode3(f4,f3)
        d2 = self.decode2(d3,f2)
        d1 = self.decode1(d2,f1)
        classifier = self.classifier(d1)
        return F.interpolate(classifier, size=x.shape[2:], align_corners=False, mode="bilinear")


def build_model(name, pretrained=True):
    if name not in ("fcn", "skip"):
        raise ValueError("Modelo desconocido: use fcn o skip.")
    return {"fcn": FCNLite, "skip": SkipSegmenter}[name](pretrained)
