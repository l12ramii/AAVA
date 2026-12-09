"""Bucle proporcionado. El alumnado solo necesita una ejecución breve."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import torch
from componentes import calendario, training_loss
from modelo import Denoiser
from preparar_datos import preparar, configuracion_datos, argumentos_datos

CONFIG = dict(T=100, beta_inicio=1e-4, beta_fin=0.12)


def entrenar(pasos=50, salida=None, datos='datos', device='cpu', batch=32, temprano=100,
             dataset='fashion', categorias=None, train_por_clase=1000, val_por_clase=100):
    if pasos < 1 or batch < 1 or temprano < 1:
        raise ValueError('pasos, batch y temprano deben ser positivos')
    if salida is None:
        salida = 'resultados/quickdraw' if dataset == 'quickdraw' else 'resultados/entrenamiento_breve'
    out = Path(salida)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'final.pt').exists() or (out / 'historial.json').exists():
        raise ValueError('Usa una carpeta nueva para conservar el experimento anterior.')
    torch.set_num_threads(4)
    torch.manual_seed(2026)
    x, val, manifest = preparar(datos, dataset, categorias, train_por_clase, val_por_clase)
    model = Denoiser().to(device)
    schedule = calendario(**CONFIG, device=device)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    g = torch.Generator().manual_seed(2026)
    history = []
    start = time.perf_counter()
    def guardar(nombre, step):
        torch.save({'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    'config': CONFIG, 'pasos': step, 'semilla': 2026, 'batch': batch,
                    'lr': 0.001, 'arquitectura': 'Denoiser-v1', 'datos_config': configuracion_datos(manifest),
                    'manifest_sha256': hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()}, out / nombre)
    for step in range(1, pasos + 1):
        model.train()
        ids = torch.randint(len(x), (batch,), generator=g)
        x0 = x[ids].to(device)
        t = torch.randint(CONFIG['T'], (batch,), device=device)
        loss = training_loss(model, x0, t, torch.randn_like(x0), schedule)
        if not torch.isfinite(loss):
            raise RuntimeError('Pérdida no finita')
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        history.append({'paso': step, 'loss': loss.item()})
        if step == temprano:
            guardar('temprano.pt', step)
        if step % 100 == 0:
            print(f'{step}/{pasos}: loss={loss.item():.4f}, segundos={time.perf_counter()-start:.1f}', flush=True)
    guardar('final.pt', pasos)
    (out / 'historial.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    summary = {'pasos': pasos, 'segundos': time.perf_counter()-start, 'device': device,
               'datos_config': configuracion_datos(manifest), 'n_train': len(x), 'n_val': len(val),
               'torch': str(torch.__version__), 'parametros': sum(p.numel() for p in model.parameters()),
               'nota': 'Entrenamiento desde cero; no hay selección de checkpoint por validación.'}
    (out / 'resumen.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(summary)
    return history


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--pasos', type=int, default=50)
    p.add_argument('--salida', default=None)
    p.add_argument('--datos', default='datos')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--temprano', type=int, default=100)
    argumentos_datos(p)
    args = p.parse_args()
    if args.pasos < 1 or args.batch < 1:
        p.error('pasos y batch deben ser positivos')
    entrenar(**vars(args))
