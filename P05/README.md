# Difusión · Inicio rápido

1. Descomprime tu ZIP: debe aparecer una carpeta `Difusion/`.
2. Abre `practica.ipynb`. En Colab, sube el notebook y sigue la celda de carga del ZIP. En local, abre Jupyter desde `Difusion/` con Python 3.11–3.13.
3. Ejecuta preparación, completa la celda de `componentes.py` y sigue el orden. La plantilla falla hasta resolver las tareas.

La instalación usa el Python del kernel. No hace falta OpenCV, torchvision, cuenta en Hugging Face ni GPU. La primera preparación descarga unos 26 MB de Fashion-MNIST; conserva `datos/` para trabajar después sin conexión. Los dos checkpoints vienen incluidos en `pesos/`.

## Terminal (alternativa)

Desde `Difusion/`, en un entorno Python propio:

```text
python -m pip install -r requirements.txt
python -m unittest -v test_componentes
python entrenar.py --pasos 50
python experimento.py --semilla 123 --salida resultados/semilla123
python experimento.py --semilla 456 --salida resultados/semilla456
```

Para Jupyter local instala además `jupyterlab` en ese entorno y ejecuta `python -m jupyter lab`. Selecciona ese mismo entorno como kernel. En Colab utiliza las celdas incluidas.

Si tu distribución ya contiene resultados (versión del profesor), el notebook está en modo `verificar`. Para repetir el ensayo desde terminal usa una salida nueva, por ejemplo `python entrenar.py --pasos 50 --salida resultados/otro_ensayo`.

## Guardar y continuar

Guarda notebook, código y resultados antes de cerrar Colab; `/content` es temporal. Para continuar, usa una sesión nueva y sube el ZIP de trabajo y los pesos del kit. El entrenamiento breve no se reanuda: si se interrumpe, repite 50 pasos en otra carpeta. La sesión 2 usa siempre los pesos proporcionados.

La celda de código del notebook escribe `componentes.py`: conserva ahí tus cambios. Si editas el `.py` externamente, actualiza también esa celda para no sobrescribir tu solución. Los comandos usan procesos nuevos y cargan la última versión guardada.

## Problemas habituales

- `NotImplementedError`: queda una tarea pendiente; no es un fallo de instalación.
- No hay GPU: deja CPU; el trabajo obligatorio no necesita CUDA.
- No se encuentran pesos: conserva `pesos/temprano.pt` y `pesos/final.pt` junto al notebook.
- No se puede descargar: ejecuta la preparación con conexión y conserva los dos `.gz` verificados.
- Resultados ya existentes: usa modo `verificar` o una carpeta nueva para otro entrenamiento. No borres experimentos para mezclar configuraciones.

Consulta `ENUNCIADO.md` para tareas y evaluación. Los tiempos medidos y las limitaciones de la validación están en el directorio maestro de la práctica.

## Quick, Draw! (opcional)

Abre `quickdraw.ipynb` o consulta `QUICKDRAW.md`. Permite elegir categorías y entrenar nuevos pesos con la misma red y las mismas cinco funciones. Fashion-MNIST sigue siendo el recorrido por defecto; sus pesos no son pesos de dibujos.
