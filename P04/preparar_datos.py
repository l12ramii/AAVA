"""Descarga oficial, comprobación de integridad y manifiesto por persona."""
# MJMJ/2026

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import urllib.request
import zipfile

BASE = 'https://www.wisdom.weizmann.ac.il/~vision/VideoAnalysis/Demos/SpaceTimeActions/DB/'
CLASES = ['bend', 'jack', 'jump', 'pjump', 'run', 'walk', 'wave1', 'wave2']
PERSONAS = {'train': ['daria', 'denis', 'eli', 'ido', 'ira'],
            'val': ['lena', 'lyova'], 'test': ['moshe', 'shahar']}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def preparar(destino='datos'):
    root = Path(destino)
    (root / 'originales').mkdir(parents=True, exist_ok=True)
    (root / 'videos').mkdir(exist_ok=True)
    lock_path = Path(__file__).with_name('fuentes_verificadas.json')
    locked = json.loads(lock_path.read_text(encoding='utf-8')) if lock_path.exists() else {}
    fuentes, registros = [], []
    for clase in CLASES:
        archivo = root / 'originales' / (clase + '.zip')
        url = BASE + archivo.name
        if not archivo.exists():
            print('Descargando', url, flush=True)
            temporal = archivo.with_suffix('.part')
            request = urllib.request.Request(url, headers={'User-Agent': 'ActionPrint-docencia/1.0'})
            with urllib.request.urlopen(request, timeout=120) as response, temporal.open('wb') as f:
                shutil.copyfileobj(response, f)
            with zipfile.ZipFile(temporal) as z:
                if z.testzip() is not None:
                    raise ValueError('ZIP corrupto: ' + str(temporal))
            temporal.replace(archivo)
        digest = sha256(archivo)
        if clase in locked and digest != locked[clase]['sha256']:
            raise ValueError(f'El archivo {clase} no coincide con la versión verificada. Consulta al profesor.')
        fuentes.append({'clase': clase, 'url': url, 'bytes': archivo.stat().st_size, 'sha256': digest})
        with zipfile.ZipFile(archivo) as z:
            if z.testzip() is not None:
                raise ValueError('ZIP corrupto: ' + str(archivo))
            for member in sorted(z.namelist()):
                if not member.lower().endswith('.avi'):
                    continue
                nombre = Path(member).name
                match = re.fullmatch(r'([a-z]+)_' + clase + r'(\d*)\.avi', nombre)
                if not match:
                    raise ValueError('Nombre no previsto: ' + nombre)
                persona = match[1]
                split = next((s for s, ps in PERSONAS.items() if persona in ps), None)
                if split is None:
                    raise ValueError('Persona no prevista: ' + persona)
                out = root / 'videos' / nombre
                # Nunca sobrescribir un original existente; comprobar su contenido.
                contenido = z.read(member)
                if out.exists():
                    if sha256(out) != hashlib.sha256(contenido).hexdigest():
                        raise ValueError('Vídeo local modificado: ' + str(out))
                else:
                    out.write_bytes(contenido)
                registros.append({'id': out.stem, 'archivo': 'videos/' + nombre,
                                  'persona': persona, 'clase': clase, 'split': split,
                                  'sha256': sha256(out)})
    ids = [r['id'] for r in registros]
    if len(set(ids)) != len(ids):
        raise ValueError('Identificadores duplicados')
    for clase in CLASES:
        for ps in PERSONAS.values():
            for persona in ps:
                if not any(r['persona'] == persona and r['clase'] == clase for r in registros):
                    raise ValueError(f'Falta {persona}/{clase}')
    manifest = {'version': 1, 'clases': CLASES, 'personas': PERSONAS,
                'fuentes': fuentes, 'videos': registros}
    (root / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('Preparados', len(registros), 'vídeos:', {s: sum(r['split'] == s for r in registros) for s in PERSONAS})
    return manifest


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--destino', default='datos')
    preparar(p.parse_args().destino)
