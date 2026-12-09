# ActionPrint · AAVA · Tema 5

Reconocer ocho acciones con MEI y MHI. Solo CPU; no se necesita PyTorch ni GPU.

## Inicio en Colab Free

1. Descomprime el ZIP en tu equipo y abre `practica.ipynb` mediante **Archivo → Subir cuaderno** de Colab.
2. Ejecuta la primera celda: pedirá el **ZIP original de esta versión** y lo extraerá en `/content/ActionPrint`. No subas únicamente el notebook: necesita el código de apoyo.
3. Ejecuta la instalación y descarga. Completa las cinco funciones de la celda **Código de trabajo**. Esa celda guarda `componentes.py`; vuelve a ejecutarla después de cada edición.
4. Avanza por las comprobaciones y experimentos. Trabaja con CPU (entorno estándar).
5. Antes de cerrar, ejecuta la celda de entrega y descarga también el notebook desde el menú **Archivo → Descargar → .ipynb**. La sesión de Colab es temporal. Para recuperar trabajo, sube tu ZIP de entrega y abre tu notebook guardado.

La descarga se hace desde la universidad autora, sin registro. Los ocho ZIP oficiales se conservan en `datos/originales/`; los AVI extraídos en `datos/videos/`. Se necesita conexión para la primera descarga. La preparación comprueba el SHA-256 de cada ZIP. El manifiesto registra URL, hashes y particiones. Reserva aproximadamente 1 GB libre para datos y resultados. No redistribuyas los vídeos dentro de tu entrega.

## Inicio local

Python 3.10–3.13 recomendado. Desde esta carpeta:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install jupyterlab
python -m jupyter lab practica.ipynb
```

El notebook es el recorrido principal. Alternativa sin Jupyter: edita `componentes.py` y ejecuta:

```bash
python preparar_datos.py
python -m unittest -v
python experimento.py --split val --salida resultados/val
# Solo cuando hayas terminado el desarrollo y fijado el protocolo:
python experimento.py --split test --salida resultados/test
```

Elige **un lugar de edición**: celda del notebook o archivo `.py`. Ejecutar la celda de código sobrescribe `componentes.py` con lo que figure en ella. Si editas el `.py`, actualiza esa celda antes de entregar el notebook.

## Archivos

| Archivo | Uso |
|---|---|
| `ENUNCIADO.md` | Tareas, protocolo y rúbrica |
| `practica.ipynb` | Trabajo guiado, código y evidencias |
| `componentes.py` | Las cinco funciones del alumnado |
| `soporte.py`, `experimento.py` | Lectura, descriptor, SVM, gráficos y registros proporcionados |
| `preparar_datos.py`, `fuentes_verificadas.json` | Descarga reproducible y verificación |
| `test_componentes.py` | Comprobaciones con casos manuales |
| `INFORME_PLANTILLA.md` | Memoria breve |

Si falla la red, vuelve a ejecutar la descarga: reutiliza los ZIP completos. Si aparece una discrepancia de hash, consulta al profesor; no desactives la verificación. Si no hay movimiento, revisa el tipo numérico al restar y el umbral. Un `NotImplementedError` indica una tarea pendiente, no un fallo de instalación.
