# FaceMatch · P3 Identificación de personas

Recorrido oficial: **editar y probar en Linux local → descargar LFW y extraer características (CPU) → entrenar y evaluar (CPU, segundos por ejecución)**. Colab es opcional (el notebook funciona igual allí). No necesitas GPU. Lee `ENUNCIADO.md` (qué hacer, fórmulas y qué entregar), `CONTRATOS.md` y sigue `practica.ipynb`.

## 1. Entorno

Python 3.10–3.13. Desde la carpeta `P3_FaceMatch`:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip   # el pip que trae el venv puede ser antiguo y fallar al instalar torch
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-notebook.txt
python -m jupyter lab practica.ipynb
```

## 2. Pruebas

```bash
python -m pytest -q tests/test_contracts.py            # T0–T5, sin red ni datos
python -m pytest -q -k sampler                         # T0
python -m pytest -q -k 'dist or triplet'               # T1–T2
python -m pytest -q -k arcface                         # T3
python -m pytest -q -k 'rates or rank'                 # T4–T5
python -m pytest -q tests/test_pipeline.py             # recorrido completo con un LFW sintético
```

En la plantilla, las pruebas de las tareas pendientes fallan con `NotImplementedError`.

## 3. Datos y características

```bash
python prepare_data.py --download                 # ≈233 MB, crea data/lfw_funneled y splits/default.json
python extract_features.py                        # DINOv2 ViT-S/14, 224×224 → features/dinov2_vits14_224.pt
```

La descarga usa el espejo de figshare que emplea scikit-learn y comprueba el SHA-256. Si se corta, vuelve a ejecutar la orden. La extracción descarga una vez DINOv2 desde GitHub con `torch.hub` (≈85 MB) y tarda entre 5 y 15 minutos en CPU. Si tienes GPU la usa automáticamente y tarda menos, con el mismo resultado. Solo se hace una vez. Los avisos `xFormers is not available` son normales: xFormers es una librería opcional para acelerar DINOv2 y no hace falta. No cambies `splits/default.json` una vez empezado. Si cambias la partición, usa otra ruta (`--output`) y vuelve a extraer.

## 4. Entrenar, evaluar y analizar

```bash
python train.py --loss triplet --out results/triplet
python train.py --loss arcface --out results/arcface
python evaluate.py --split val --models triplet=results/triplet/best.pt arcface=results/arcface/best.pt
```

Hiperparámetros:\
`--margin` (triplet, α)\
`--scale`, `--arc-margin` (ArcFace)\
`--p`, `--k`, `--epochs`, `--lr`, `--embedding-dim`, `--hidden`, `--seed` (comunes).

Cada ejecución necesita una carpeta nueva (o `--overwrite`).\
Salidas: `best.pt` (época con menor FNMR de validación a FMR = 1 %), `config.json`, `history.json`, `summary.json` y `curves.png`.

`evaluate.py` añade siempre el baseline `extractor` (las características de DINOv2 sin cabeza) y produce `comparison.csv`, `per_probe.csv`, `metrics.json`, `histograms.png`, `det.png` y `cmc.png`.\
τ se fija **siempre en validación** (`--fmr 0.01`).\
La evaluación en test (`--split test`) se ejecuta una sola vez, al final.

```bash
python analyze.py --split test --models triplet=... arcface=... --probes ID1 ID2 ID3 ID4
```

Genera `embeddings_2d.png` (t-SNE) y `retrieval_<modelo>.png` (top-5 en la galería para los probes elegidos).

## 5. Entrega

Responde P1–P4 en las celdas «Respuesta» del notebook. Copia `INFORME_PLANTILLA.md` a `memoria/INFORME.md`, responde P5–P9 (máximo cuatro páginas más portada) y exporta `memoria/INFORME.pdf`. La última celda del notebook guarda `environment.txt`. Entrega un ZIP con raíz `P3_FaceMatch/` y la estructura de la sección «Qué hay que entregar» de `ENUNCIADO.md`, sin `data/`, `features/`, `.venv` ni cachés:

```bash
zip -r P3_FaceMatch_entrega.zip P3_FaceMatch -x '*/.venv/*' '*/data/*' '*/features/*' '*/__pycache__/*' '*/.pytest_cache/*'
```
