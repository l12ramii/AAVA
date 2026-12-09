"""Comparación controlada proporcionada. Figuras y MSE con los mismos ruidos."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from componentes import calendario, q_sample, generar
from modelo import Denoiser
from preparar_datos import preparar, indices_validacion, argumentos_datos


def cuadricula(images, destino, titulo):
    n = len(images)
    fig, axs = plt.subplots((n + 3) // 4, 4, figsize=(7, 1.8 * ((n + 3) // 4)), squeeze=False)
    for ax, x in zip(axs.flat, images):
        ax.imshow(x.squeeze().numpy().clip(-1, 1), cmap='gray', vmin=-1, vmax=1)
    for ax in axs.flat:
        ax.axis('off')
    fig.suptitle(titulo)
    fig.tight_layout()
    fig.savefig(destino, dpi=120)
    plt.close(fig)


def cargar(path, device='cpu'):
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    if ckpt['arquitectura'] != 'Denoiser-v1':
        raise ValueError('Arquitectura incompatible')
    model = Denoiser().to(device)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    return model, calendario(**ckpt['config'], device=device), ckpt


@torch.no_grad()
def comparar(pesos='pesos', salida=None, datos='datos', semilla=123, n=16,
             dataset=None, categorias=None, train_por_clase=None, val_por_clase=None):
    torch.set_num_threads(4)
    paths = [Path(pesos) / name for name in ('temprano.pt', 'final.pt')]
    loaded = [cargar(path) for path in paths]
    # El checkpoint decide los datos por defecto; no confundir pesos de prendas con dibujos.
    data_config = dict(loaded[-1][2].get('datos_config', {'dataset': 'fashion'}))
    for k, v in dict(dataset=dataset, categorias=categorias, train_por_clase=train_por_clase,
                     val_por_clase=val_por_clase).items():
        if v is not None:
            data_config[k] = v
    _, val, manifest = preparar(datos, **data_config)
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    for _, _, ckpt in loaded:
        if ckpt.get('manifest_sha256') != digest:
            raise ValueError('Los datos/particiones no corresponden al checkpoint. Usa sus categorías y tamaños originales.')
    if loaded[0][2]['config'] != loaded[1][2]['config']:
        raise ValueError('Los checkpoints deben compartir calendario.')
    if salida is None:
        salida = 'resultados/comparacion_quickdraw' if data_config['dataset'] == 'quickdraw' else 'resultados/comparacion'
    out = Path(salida)
    out.mkdir(parents=True, exist_ok=True)
    protocolo = {'semilla': semilla, 'n': n, 'device': 'cpu',
                 'sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}
    cfg = out / 'protocolo.json'
    if cfg.exists() and json.loads(cfg.read_text()) != protocolo:
        raise ValueError('Usa una salida nueva para otro experimento.')
    cfg.write_text(json.dumps(protocolo, indent=2), encoding='utf-8')
    indices = indices_validacion(manifest)
    x0 = val[indices]
    g = torch.Generator().manual_seed(42)
    ruido = torch.randn(x0.shape, generator=g)
    results, config = {}, None
    for path, (model, schedule, ckpt) in zip(paths, loaded):
        if config is not None and ckpt['config'] != config:
            raise ValueError('Los checkpoints deben compartir calendario.')
        config = ckpt['config']
        # Calentamiento fuera de la medida de generación.
        model(torch.zeros(1, 1, 28, 28), torch.zeros(1, dtype=torch.long))
        start = time.perf_counter()
        images, trace = generar(model, schedule, n, semilla)
        seconds = time.perf_counter() - start
        if not torch.isfinite(images).all():
            raise RuntimeError('Muestras no finitas')
        cuadricula(images, out / f'{path.stem}.png', f'{path.stem}: {ckpt["pasos"]} actualizaciones')
        fig, axs = plt.subplots(4, 4, figsize=(7, 7))
        for col, (t, batch) in enumerate(trace.items()):
            for row in range(4):
                axs[row, col].imshow(batch[row % n, 0].numpy().clip(-1, 1), cmap='gray', vmin=-1, vmax=1)
                axs[row, col].axis('off')
                if row == 0:
                    axs[row, col].set_title(f'Estado {t}')
        fig.tight_layout()
        fig.savefig(out / f'trayectoria_{path.stem}.png', dpi=120)
        plt.close(fig)
        mse = {}
        for i in (0, 24, 49, 99):
            t = torch.full((len(x0),), i, dtype=torch.long)
            xt = q_sample(x0, t, ruido, schedule)
            mse[str(i)] = (model(xt, t) - ruido).square().mean().item()
        results[path.stem] = {'pasos_entrenamiento': ckpt['pasos'], 'mse_ruido_por_indice': mse,
                              'segundos_generacion': seconds, 'muestras': n,
                              'fraccion_fuera_rango': ((images < -1) | (images > 1)).float().mean().item()}
        np.savez_compressed(out / f'muestras_{path.stem}.npz', images=images.numpy(),
                            **{f'estado_{k}': v.numpy() for k, v in trace.items()})
    (out / 'metricas.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    (out / 'entorno.json').write_text(json.dumps({'python': platform.python_version(),
        'torch': str(torch.__version__), 'numpy': np.__version__, 'matplotlib': matplotlib.__version__,
        'plataforma': platform.platform(), 'hilos_torch': torch.get_num_threads()}, indent=2), encoding='utf-8')
    (out / 'validacion_indices.json').write_text(json.dumps([manifest['val_indices'][i] for i in indices.tolist()]), encoding='utf-8')
    (out / 'datos_config.json').write_text(json.dumps(data_config, indent=2), encoding='utf-8')
    print(json.dumps(results, indent=2))
    return results


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--pesos', default='pesos')
    p.add_argument('--salida', default=None)
    p.add_argument('--datos', default='datos')
    p.add_argument('--semilla', type=int, default=123)
    p.add_argument('--n', type=int, default=16)
    argumentos_datos(p)
    p.set_defaults(dataset=None, train_por_clase=None, val_por_clase=None)
    a = p.parse_args()
    if a.n < 1:
        p.error('n debe ser positivo')
    comparar(**vars(a))
