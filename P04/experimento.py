"""Comparación proporcionada. Por defecto SOLO evalúa validación."""
# MJMJ/2026

import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.svm import SVC
from componentes import representar, evaluar
from soporte import cargar_manifest, leer_video, descriptor, dibujar_confusion, figura_huellas, inversion_temporal


def ejecutar(datos='datos', salida='resultados/val', split='val', umbral=15, tau=31):
    if split not in ('val', 'test'):
        raise ValueError('Evaluar val o test')
    root, manifest = cargar_manifest(datos)
    out = Path(salida)
    out.mkdir(parents=True, exist_ok=True)
    config = {'split': split, 'umbral': umbral, 'tau': tau, 'frames': 32,
              'clasificador': 'SVC RBF C=10 gamma=scale', 'descriptor': '32x32 L2',
              'manifest_sha256': hashlib.sha256((root / 'manifest.json').read_bytes()).hexdigest()}
    # Evita mezclar resultados incompatibles sin avisar.
    cfg_path = out / 'config.json'
    if cfg_path.exists() and json.loads(cfg_path.read_text()) != config:
        raise ValueError('Usa una carpeta nueva para otra configuración.')
    cfg_path.write_text(json.dumps(config, indent=2), encoding='utf-8')
    clases = manifest['clases']
    records = [r for r in manifest['videos'] if r['split'] in ('train', split)]
    start = time.perf_counter()
    features = {k: [] for k in ('MEI', 'MHI')}
    for r in records:
        frames = leer_video(root / r['archivo'])
        for tipo in features:
            x, _ = representar(frames, tipo, umbral, tau, descriptor)
            features[tipo].append(x)
    feature_seconds = time.perf_counter() - start
    train = np.array([r['split'] == 'train' for r in records])
    y = np.array([clases.index(r['clase']) for r in records])
    selected = [r for r in records if r['split'] == split]
    results, predictions = {}, []
    for tipo, values in features.items():
        x = np.stack(values)
        model = SVC(C=10, kernel='rbf', gamma='scale')
        t0 = time.perf_counter()
        model.fit(x[train], y[train])
        pred = model.predict(x[~train])
        metrics = evaluar(y[~train], pred, len(clases))
        metrics['fit_predict_seconds'] = time.perf_counter() - t0
        results[tipo] = metrics
        for r, p in zip(selected, pred):
            predictions.append({'id': r['id'], 'persona': r['persona'], 'real': r['clase'],
                                'modelo': tipo, 'prediccion': clases[p], 'acierto': r['clase'] == clases[p]})
        fig = dibujar_confusion(metrics['confusion'], clases, f'{tipo} · {split}')
        fig.savefig(out / f'confusion_{tipo}.png', dpi=140)
        plt.close(fig)
    results['extraccion_ambos_seconds'] = feature_seconds
    results['n_train'] = int(train.sum())
    results['n_evaluacion'] = int((~train).sum())
    (out / 'metricas.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    with (out / 'predicciones.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    # Ejemplo fijo de la partición evaluada, sin seleccionarlo por resultado.
    example = selected[0]
    frames = leer_video(root / example['archivo'])
    fig = figura_huellas(frames, umbral, tau)
    fig.savefig(out / 'huellas_ejemplo.png', dpi=140)
    plt.close(fig)
    fig, reversal = inversion_temporal(frames, umbral, tau)
    fig.savefig(out / 'inversion_ejemplo.png', dpi=140)
    plt.close(fig)
    (out / 'inversion.json').write_text(json.dumps({'id': example['id'], **reversal}, indent=2), encoding='utf-8')
    env = {'python': platform.python_version(), 'plataforma': platform.platform()}
    for package in ('numpy', 'opencv-python-headless', 'scikit-learn', 'matplotlib'):
        env[package] = importlib.metadata.version(package)
    (out / 'entorno.json').write_text(json.dumps(env, indent=2), encoding='utf-8')
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps(results, indent=2))
    return results


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--datos', default='datos')
    p.add_argument('--salida', default='resultados/val')
    p.add_argument('--split', choices=['val', 'test'], default='val')
    p.add_argument('--umbral', type=int, choices=range(0, 256), default=15, metavar='0..255')
    p.add_argument('--tau', type=int, choices=range(1, 32), default=31, metavar='1..31')
    args = p.parse_args()
    ejecutar(**vars(args))
