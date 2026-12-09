"""Infraestructura proporcionada: no contiene soluciones de T1-T5."""
# MJMJ/2026

import json
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt


def cargar_manifest(datos='datos'):
    root = Path(datos)
    return root, json.loads((root / 'manifest.json').read_text(encoding='utf-8'))


def leer_video(path, n_frames=32):
    """Decodifica todo el clip; muestreo uniforme, gris y GaussianBlur 5x5.

    Mantiene la resolución original. Si hay menos frames, utiliza todos.
    La duración se normaliza: no mide velocidad en unidades físicas.
    """
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frames.append(cv2.GaussianBlur(gray, (5, 5), 0))
    finally:
        cap.release()
    if len(frames) < 2:
        raise ValueError(f'Vídeo ilegible o demasiado corto: {path}')
    indices = np.linspace(0, len(frames) - 1, min(n_frames, len(frames))).astype(int)
    return np.stack([frames[i] for i in indices])


def descriptor(plantilla, soporte):
    """Recorta soporte común MEI, centra en cuadrado y resize 32x32 + norma L2.

    No aprende parámetros. Conserva orientación y estructura espacial.
    Una plantilla sin movimiento produce un vector cero, no NaN.
    """
    ys, xs = np.where(soporte)
    if len(xs) == 0:
        return np.zeros(1024, dtype=np.float32)
    crop = plantilla[ys.min():ys.max()+1, xs.min():xs.max()+1]
    h, w = crop.shape
    side = max(h, w)
    square = np.zeros((side, side), dtype=np.float32)
    y, x = (side-h)//2, (side-w)//2
    square[y:y+h, x:x+w] = crop
    vector = cv2.resize(square, (32, 32), interpolation=cv2.INTER_AREA).ravel()
    return (vector / max(float(np.linalg.norm(vector)), 1e-8)).astype(np.float32)


def figura_huellas(frames, umbral=15, tau=31):
    from componentes import mascara_movimiento, construir_mei, construir_mhi
    d = mascara_movimiento(frames, umbral)
    fig, axes = plt.subplots(1, 4, figsize=(11, 3), layout='constrained')
    data = [(frames[len(frames)//2], 'Fotograma', 255),
            (d[len(d)//2], 'Cambio entre frames', 1),
            (construir_mei(d), 'MEI: dónde hubo cambio', 1),
            (construir_mhi(d, tau), 'MHI: cambio más reciente', 1)]
    for ax, (im, title, vmax) in zip(axes, data):
        ax.imshow(im, cmap='gray', vmin=0, vmax=vmax)
        ax.set_title(title, fontsize=10)
        ax.axis('off')
    return fig


def inversion_temporal(frames, umbral=15, tau=31):
    from componentes import mascara_movimiento, construir_mei, construir_mhi
    d = mascara_movimiento(frames, umbral)
    dr = mascara_movimiento(frames[::-1], umbral)
    images = [construir_mei(d), construir_mei(dr), construir_mhi(d, tau), construir_mhi(dr, tau)]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3), layout='constrained')
    for ax, im, title in zip(axes, images, ['MEI original', 'MEI invertida', 'MHI original', 'MHI invertida']):
        ax.imshow(im, cmap='gray', vmin=0, vmax=1)
        ax.set_title(title)
        ax.axis('off')
    return fig, {'mei_igual': bool(np.array_equal(images[0], images[1])),
                 'mhi_diferencia_media': float(np.abs(images[2]-images[3]).mean())}


def dibujar_confusion(cm, clases, titulo):
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(6, 5), layout='constrained')
    ax.imshow(cm, cmap='Blues', vmin=0)
    for (i, j), value in np.ndenumerate(cm):
        ax.text(j, i, str(value), ha='center', va='center', color='black')
    ax.set(xticks=range(len(clases)), yticks=range(len(clases)),
           xticklabels=clases, yticklabels=clases, xlabel='Predicción', ylabel='Real', title=titulo)
    return fig
