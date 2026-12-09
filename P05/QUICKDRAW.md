# Entrenar con Quick, Draw!

Abre **`quickdraw.ipynb`** desde `Difusion/`, en CPU local o Colab. Usa el mismo `componentes.py`: en la versión estudiante deben estar resueltas las cinco tareas. El notebook no sobrescribe ese fichero.

Configura categorías, imágenes por categoría y actualizaciones. Valores iniciales: `house`, `tree`, `umbrella`; 1000 imágenes de entrenamiento y 100 de validación por categoría; 8000 actualizaciones. Puedes usar una sola categoría. La red sigue siendo **incondicional**: elegir categorías selecciona los datos, no permite pedir una categoría concreta al generar.

## Desde terminal

Ejemplo completo desde `Difusion/`:

```text
python entrenar.py --dataset quickdraw --categorias house tree umbrella --pasos 8000 --temprano 100 --salida resultados/quickdraw
python experimento.py --pesos resultados/quickdraw --salida resultados/quickdraw/comparacion123 --semilla 123
python experimento.py --pesos resultados/quickdraw --salida resultados/quickdraw/comparacion456 --semilla 456
```

Ensayo rápido para verificar instalación y conexiones (no para obtener buena calidad):

```text
python entrenar.py --dataset quickdraw --categorias house --train-por-clase 100 --val-por-clase 20 --pasos 50 --temprano 10 --salida resultados/quickdraw_prueba
python experimento.py --pesos resultados/quickdraw_prueba --salida resultados/quickdraw_prueba/comparacion
```

Los nombres deben coincidir con las [categorías oficiales](https://github.com/googlecreativelab/quickdraw-dataset/blob/master/categories.txt). Usa comillas para nombres con espacios, por ejemplo `"ice cream"`. Las categorías predeterminadas se usan si omites `--categorias`.

`--datos` cambia la carpeta de caché. Los archivos Quick, Draw! se almacenan en su subcarpeta `quickdraw/`, sin mezclar los originales de Fashion-MNIST. Para descargar y revisar dimensiones antes de entrenar:

```text
python preparar_datos.py --dataset quickdraw --categorias house tree umbrella --carpeta datos
python -m unittest -v test_datos
```

## Datos, pesos y resultados

- Se descargan los **bitmaps NumPy oficiales de 28×28**, no trazos vectoriales. Cada archivo de categoría contiene todos sus dibujos y puede ocupar decenas o cientos de MB; pedir un subconjunto pequeño reduce memoria y entrenamiento, pero no esa descarga inicial.
- La descarga se realiza por bloques y se accede a los originales mediante `mmap`; solo la selección de entrenamiento/validación se materializa en tensores. Una conexión interrumpida se vuelve a descargar, sin usar el archivo parcial.
- Se mantiene la normalización `uint8 / 127.5 - 1`, un canal y la arquitectura del kit. No se filtran dibujos por su reconocimiento: los bitmaps no incluyen ese indicador. Habrá dibujos ruidosos o ambiguos.
- La selección es reproducible por categoría, con índices de filas disjuntos para entrenamiento y validación. Los bitmaps no conservan identidad del autor; **no es una separación por autores**, ni garantiza ausencia de dibujos duplicados en filas distintas.
- Los originales se registran con URL y SHA256. Ese SHA se calcula en la primera adquisición local y detecta cambios posteriores; no se presenta como un hash publicado por Google. Cada selección tiene su propio manifiesto.
- Los checkpoints nuevos incluyen la configuración de datos. `experimento.py` la recupera y comprueba el hash completo del manifiesto antes de evaluar; rechaza otras categorías, particiones o archivos modificados.
- La comparación requiere `temprano.pt` y `final.pt`: usa `1 <= temprano < pasos`. El ensayo breve de Fashion conserva su comportamiento anterior y no necesita ambos.
- La MSE usa hasta diez imágenes por categoría: con tres categorías y al menos diez imágenes de validación por clase, son 30 imágenes. Los gráficos y generación admiten cualquier número de categorías.

Los pesos suministrados en `pesos/` **siguen siendo Fashion-MNIST**. Para Quick, Draw! debes utilizar los pesos de tu nuevo entrenamiento, como en los comandos anteriores. La compatibilidad con los checkpoints Fashion históricos está conservada.

Usa una salida nueva si cambias datos o entrenamiento. El script no reanuda entrenamientos interrumpidos. Conserva la carpeta de resultados; el notebook incluye un ZIP de trabajo con los nuevos pesos. Para repetir solo la evaluación usa `MODO='verificar'`.

## Fuente y atribución

Google, **The Quick, Draw! Dataset**, licencia **Creative Commons Attribution 4.0**. [Documentación y formatos](https://github.com/googlecreativelab/quickdraw-dataset) · [Licencia](https://github.com/googlecreativelab/quickdraw-dataset/blob/master/LICENSE).

Este kit selecciona filas de los bitmaps publicados y normaliza intensidades; no distribuye los originales dentro de sus ZIP.
