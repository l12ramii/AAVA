"""Fashion-MNIST o Quick, Draw! 28x28; particiones reproducibles, sin torchvision."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
from urllib.parse import quote
import urllib.request
import numpy as np
import torch

BASE = 'https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/'
ARCHIVOS = {
    'train-images-idx3-ubyte.gz': '8d4fb7e6c68d591d4c3dfef9ec88bf0d',
    'train-labels-idx1-ubyte.gz': '25c81989df183df01b3e8a0aad5dffbe',
}


def preparar_fashion(carpeta='datos'):
    root = Path(carpeta)
    root.mkdir(parents=True, exist_ok=True)
    for name, md5 in ARCHIVOS.items():
        p = root / name
        if not p.exists():
            tmp = p.with_suffix('.tmp')
            with urllib.request.urlopen(BASE + name, timeout=120) as r:
                tmp.write_bytes(r.read())
            if hashlib.md5(tmp.read_bytes()).hexdigest() != md5:
                raise ValueError('Hash incorrecto: ' + name)
            tmp.replace(p)
        if hashlib.md5(p.read_bytes()).hexdigest() != md5:
            raise ValueError('Archivo alterado: ' + str(p))
    images = np.frombuffer(gzip.decompress((root / 'train-images-idx3-ubyte.gz').read_bytes()), np.uint8, offset=16).reshape(-1, 28, 28)
    labels = np.frombuffer(gzip.decompress((root / 'train-labels-idx1-ubyte.gz').read_bytes()), np.uint8, offset=8)
    # Solo train oficial: 1000 por clase para entrenamiento y 100 por clase para validación.
    # La división se fija ANTES de entrenar. Test oficial no interviene en esta práctica.
    rng = np.random.default_rng(2026)
    train, val = [], []
    for c in range(10):
        ids = rng.permutation(np.flatnonzero(labels == c))
        train.extend(ids[:1000].tolist())
        val.extend(ids[1000:1100].tolist())
    manifest = {'fuente': BASE, 'md5': ARCHIVOS, 'semilla': 2026,
                'train_indices': train, 'val_indices': val, 'normalizacion': 'uint8 / 127.5 - 1'}
    (root / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    def tensor(ids):
        return torch.from_numpy(images[ids].copy()).float().unsqueeze(1) / 127.5 - 1
    return tensor(train), tensor(val), manifest


QUICKDRAW_BASE = 'https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/'
CATEGORIAS = ['house', 'tree', 'umbrella']


def sha256(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def validar_categorias(categorias):
    categorias = list(CATEGORIAS if categorias is None else categorias)
    if not categorias or len(set(categorias)) != len(categorias):
        raise ValueError('Indica al menos una categoría, sin duplicados.')
    for c in categorias:
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9 _-]*', c) or c != c.strip():
            raise ValueError('Categoría no válida: ' + repr(c))
    return categorias


def archivo_quickdraw(root, categoria):
    """Descarga por streaming; SHA local de primera adquisición, no hash del editor."""
    p = root / (categoria + '.npy')
    meta = root / (categoria + '.sha256.json')
    url = QUICKDRAW_BASE + quote(categoria, safe='') + '.npy'
    if not p.exists():
        tmp = p.with_suffix('.part')
        print('Descargando Quick, Draw!: ' + categoria, flush=True)
        with urllib.request.urlopen(url, timeout=120) as r, tmp.open('wb') as f:
            shutil.copyfileobj(r, f, length=1024*1024)
        # El editor no publica un SHA256 por .npy. Validamos formato antes de admitirlo.
        arr = np.load(tmp, mmap_mode='r', allow_pickle=False)
        if arr.dtype != np.uint8 or arr.ndim != 2 or arr.shape[1] != 784:
            raise ValueError('Formato Quick, Draw! inesperado: ' + categoria)
        del arr  # liberar mmap antes de renombrar en Windows
        digest = sha256(tmp)
        if meta.exists() and json.loads(meta.read_text())['sha256'] != digest:
            raise ValueError('La nueva descarga difiere de la adquisición registrada: ' + categoria)
        tmp.replace(p)
    digest = sha256(p)
    if meta.exists():
        record = json.loads(meta.read_text())
        if record != {'url': url, 'sha256': digest}:
            raise ValueError('Archivo Quick, Draw! alterado o procedencia incompatible: ' + categoria)
    else:
        meta.write_text(json.dumps({'url': url, 'sha256': digest}, indent=2), encoding='utf-8')
    arr = np.load(p, mmap_mode='r', allow_pickle=False)
    if arr.dtype != np.uint8 or arr.ndim != 2 or arr.shape[1] != 784:
        raise ValueError('Se esperaba uint8 [N,784]: ' + categoria)
    return arr, {'url': url, 'sha256': digest, 'n_imagenes': len(arr)}


def preparar_quickdraw(carpeta='datos', categorias=None, train_por_clase=1000, val_por_clase=100):
    categorias = validar_categorias(categorias)
    if train_por_clase < 1 or val_por_clase < 1:
        raise ValueError('Las cantidades por categoría deben ser positivas.')
    root = Path(carpeta) / 'quickdraw'
    root.mkdir(parents=True, exist_ok=True)
    manifest = {'dataset': 'quickdraw', 'fuente': QUICKDRAW_BASE, 'licencia': 'CC BY 4.0',
                'categorias': categorias, 'semilla': 2026, 'train_por_clase': train_por_clase,
                'val_por_clase': val_por_clase, 'archivos': {}, 'train_indices': [], 'val_indices': [],
                'train_etiquetas': [], 'val_etiquetas': [], 'normalizacion': 'uint8 / 127.5 - 1'}
    train, val = [], []
    for label, categoria in enumerate(categorias):
        images, info = archivo_quickdraw(root, categoria)
        if len(images) < train_por_clase + val_por_clase:
            raise ValueError('No hay suficientes dibujos en ' + categoria)
        # Semilla independiente de posición: reordenar las categorías no cambia sus dibujos.
        seed = int.from_bytes(hashlib.sha256(('2026:' + categoria).encode()).digest()[:8], 'little')
        ids = np.random.default_rng(seed).permutation(len(images))[:train_por_clase + val_por_clase]
        for split, selected, target in [('train', ids[:train_por_clase], train), ('val', ids[train_por_clase:], val)]:
            target.append(np.array(images[selected], copy=True).reshape(-1, 28, 28))
            manifest[split + '_indices'].extend({'categoria': categoria, 'indice': int(i)} for i in selected)
            manifest[split + '_etiquetas'].extend([label] * len(selected))
        manifest['archivos'][categoria] = info
        del images
    # Un manifiesto por configuración: cambiar selección no pisa la anterior.
    key = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:16]
    (root / ('manifest_' + key + '.json')).write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    def tensor(parts):
        return torch.from_numpy(np.concatenate(parts)).float().unsqueeze(1) / 127.5 - 1
    return tensor(train), tensor(val), manifest


def preparar(carpeta='datos', dataset='fashion', categorias=None, train_por_clase=1000, val_por_clase=100):
    if dataset == 'quickdraw':
        return preparar_quickdraw(carpeta, categorias, train_por_clase, val_por_clase)
    if dataset != 'fashion':
        raise ValueError('Dataset desconocido: ' + str(dataset))
    if categorias is not None or train_por_clase != 1000 or val_por_clase != 100:
        raise ValueError('El protocolo Fashion del kit es fijo; estas opciones son para Quick, Draw!.')
    # Mantener idénticos datos y manifiesto de los checkpoints Fashion históricos.
    return preparar_fashion(carpeta)


def configuracion_datos(manifest):
    return {'dataset': manifest.get('dataset', 'fashion'), 'categorias': manifest.get('categorias'),
            'train_por_clase': manifest.get('train_por_clase', 1000),
            'val_por_clase': manifest.get('val_por_clase', 100)}


def indices_validacion(manifest, por_clase=10):
    """Primeras hasta diez imágenes por clase, sin asumir número de categorías."""
    labels = manifest.get('val_etiquetas')
    if labels is None:  # compatibilidad con el manifiesto Fashion original
        if len(manifest['val_indices']) != 1000:
            raise ValueError('Manifiesto sin etiquetas de validación compatible.')
        labels = [c for c in range(10) for _ in range(100)]
    return torch.tensor([i for c in sorted(set(labels))
                         for i in [j for j, label in enumerate(labels) if label == c][:por_clase]], dtype=torch.long)


def argumentos_datos(parser):
    parser.add_argument('--dataset', choices=['fashion', 'quickdraw'], default='fashion')
    parser.add_argument('--categorias', nargs='+', default=None, help='Quick Draw: nombres oficiales en inglés; usar comillas si contienen espacios')
    parser.add_argument('--train-por-clase', type=int, default=1000)
    parser.add_argument('--val-por-clase', type=int, default=100)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--carpeta', default='datos')
    argumentos_datos(parser)
    a, b, _ = preparar(**vars(parser.parse_args()))
    print('Train:', tuple(a.shape), 'Val:', tuple(b.shape))
