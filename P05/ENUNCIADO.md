# Práctica 5 · Del ruido a la prenda

**AAVA · Tema 6 · Modelos generativos de elementos visuales**

Construirás las operaciones de un DDPM que genera prendas de 28×28 píxeles. Al terminar podrás explicar qué aprende el denoiser, cómo se genera desde ruido y qué cambia con el entrenamiento. Es difusión incondicional en píxeles: no utiliza texto ni un espacio latente como Stable Diffusion.

## 1. Punto de partida

Se proporcionan Fashion-MNIST, una U-Net pequeña, el bucle de entrenamiento, dos checkpoints de una misma ejecución, gráficos y pruebas. Completa **solo cinco funciones en `componentes.py`**, desde la celda del notebook o con un editor. El notebook es la ruta recomendada en CPU local o Colab Free; no necesitas GPU.

| Tarea | Implementación | Evidencia |
|---|---|---|
| T1 | Calendario de ruido | Prueba y valor final de alpha_bar |
| T2 | Difusión directa | Figura de una imagen con cuatro niveles de ruido |
| T3 | Pérdida de entrenamiento | Prueba de gradientes y curva de 50 actualizaciones |
| T4 | Paso inverso | Prueba del último paso sin ruido |
| T5 | Generación completa | Cuadrículas y trayectoria de generación |

Los datos usan 1000 imágenes de cada clase para entrenamiento y 100 para validación, sin solapamiento y tomadas únicamente del train oficial. Las etiquetas solo sirven para equilibrar la selección: **no se suministran al modelo**. El manifiesto registra los índices. La práctica compara checkpoints predeterminados; no estima rendimiento sobre el test oficial.

### Origen y descarga de los datos

Al preparar los datos por primera vez, conecta el equipo a Internet. El script `preparar_datos.py` descarga los archivos que faltan y reutiliza las copias locales en las siguientes ejecuciones.

- **Fashion-MNIST (práctica principal).** El script descarga las imágenes y las etiquetas del conjunto de entrenamiento oficial y las guarda en `datos/`. A partir de esos dos archivos construye las particiones de entrenamiento y validación de la práctica. [Repositorio original de Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) · [Imágenes](https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/train-images-idx3-ubyte.gz) · [Etiquetas](https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/train-labels-idx1-ubyte.gz)
- **Quick, Draw! (práctica optativa).** Elige las categorías en `quickdraw.ipynb`. El script descarga un archivo NumPy completo por categoría y lo guarda en `datos/quickdraw/`, incluso si solo utilizas una parte de los dibujos para entrenar. [Repositorio original de Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) · [Ejemplo de descarga para la categoría house](https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/house.npy)

## 2. Del dato al ruido: T1–T3

**Convención única:** las ecuaciones usan tiempos 1,…,T; los arrays y el código usan índices `i=0,…,T-1`. Por tanto, `alpha_bar[0]` es alpha del primer paso, no 1. El estado limpio se denomina x0.

**T1 · Calendario.** Construye beta lineal, alpha=1−beta y su producto acumulado alpha_bar. Configuración del kit: T=100, beta inicial=0.0001, beta final=0.12. Este calendario corto se ha elegido para terminar cerca de ruido puro; no copies los extremos de un calendario de 1000 pasos sin comprobar su efecto. Imprime `alpha_bar[-1]` y explica qué indica sobre la señal restante.

**T2 · Difusión directa.** Implementa:

`xt = sqrt(alpha_bar[i]) * x0 + sqrt(1-alpha_bar[i]) * epsilon`

Cada imagen del lote puede tener un índice distinto. Usa `coeficiente`, ya resuelta, para adaptar las dimensiones. x0 está en [−1,1] y epsilon es normal estándar. No recortes xt: puede salir del rango. Para la figura, usa la misma imagen y la misma realización de epsilon en los cuatro índices; son muestras marginales acopladas para comparar niveles, no una trayectoria Markov simulada paso a paso.

**T3 · Aprendizaje.** Genera xt, evalúa `modelo(xt,i)` y devuelve el error cuadrático medio frente a epsilon. No frente a x0. Conserva gradientes. Ejecuta las pruebas T1–T3 y el entrenamiento de **50 actualizaciones** proporcionado. Dibuja la curva; su oscilación es normal porque cambian imágenes, tiempos y ruido. Este ensayo verifica el mecanismo, no pretende obtener un buen generador.

Responde brevemente: ¿por qué conocemos epsilon al entrenar? ¿Por qué basta muestrear un tiempo por imagen durante entrenamiento?

## 3. Del ruido a una imagen: T4–T5

**T4 · Paso inverso.** La media se calcula como:

`mu = (xt - beta[i]/sqrt(1-alpha_bar[i]) * modelo(xt,i)) / sqrt(alpha[i])`

Devuelve `mu + sqrt(beta[i])*z`, con z normal estándar, excepto si `i=0`: en ese último paso devuelve solo mu. Esta práctica fija la varianza inversa a beta. No la sustituyas por otra ni recortes los estados intermedios.

**T5 · Generación.** Comienza con ruido normal estándar y recorre todos los índices en orden descendente. Usa `p_sample`, `modelo.eval()`, ausencia de gradientes y un generador aleatorio con semilla. Devuelve imágenes y estados intermedios según el contrato del código. Ejecuta todas las pruebas.

Carga los pesos proporcionados, sin sustituirlos por el ensayo de 50 pasos. Genera 16 imágenes por checkpoint con semilla 123 y después repite con 456. Usa el mismo calendario, tamaño de lote y semilla al comparar temprano y final. El experimento proporcionado guarda las muestras sin recortar; solo limita el rango al dibujar.

## 4. Comparar y explicar

Completa una tabla con las actualizaciones de cada checkpoint, MSE de predicción de ruido en los cuatro índices y tiempo de generación. La MSE se mide en 100 imágenes fijas de validación con el mismo ruido para ambos modelos. El tiempo corresponde al lote completo en tu equipo, excluyendo carga y calentamiento; no es un benchmark entre equipos.

La segunda semilla cambia las muestras generadas, no el ruido de evaluación: las MSE de un mismo checkpoint deben repetirse. Basta incluirlas una vez en la tabla.

Selecciona, indicando semilla y posición en la cuadrícula:

- Dos resultados reconocibles y dos ambiguos o defectuosos del checkpoint final; si todos son malos, presenta los mejores y los peores y decláralo.
- Una trayectoria en la que se aprecie cómo se forma una prenda.
- Un ejemplo de diferencia entre temprano y final usando la misma posición y semilla. No esperes que ambos mantengan exactamente la misma clase de prenda.

Contesta: ¿menor MSE implica necesariamente mejor imagen? ¿Qué diversidad observas? ¿Qué no puedes concluir con solo 32 muestras por checkpoint? ¿Por qué no podemos simplemente restar el ruido exacto durante generación?

No se exige FID con tan pocas muestras. No se evalúa por producir las imágenes más bonitas ni por entrenar más tiempo. Una interpretación correcta de resultados imperfectos también obtiene la máxima nota.

## 5. Entrega y evaluación

Entrega un ZIP con `componentes.py`, el notebook ejecutado, una memoria de **dos páginas como máximo** siguiendo `INFORME_PLANTILLA.md` y `resultados/`. Incluye protocolo, métricas y evidencias de ambas semillas. No incluyas datos, entornos ni los pesos proporcionados. El notebook contiene una celda de empaquetado; guarda el notebook antes y, en Colab, descarga también su copia actual desde Archivo.

| Apartado | Peso |
|---|---:|
| T1 y T2: calendario y difusión directa | 20 % |
| T3: pérdida, gradientes y ensayo breve | 20 % |
| T4 y T5: paso inverso y generación | 30 % |
| Comparación controlada y análisis con evidencias | 25 % |
| Reproducibilidad, claridad y fuentes/ayudas declaradas | 5 % |

Para volver a ejecutar sin repetir el entrenamiento, usa el modo `verificar` del notebook: conserva los resultados previos y vuelve a generar las comparaciones. Si cambias la configuración, utiliza otra carpeta.

**Extensiones opcionales:** aumentar el entrenamiento o estudiar otra semilla. No cambies arbitrariamente el calendario al cargar pesos ni saltes pasos del DDPM; acelerar el muestreo requiere un método compatible, fuera del recorrido obligatorio.

## Fuentes

- Ho, Jain y Abbeel (2020), [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239): algoritmos de aprendizaje y muestreo. La red y el calendario de este kit son una adaptación docente reducida.
- Xiao, Rasul y Vollgraf (2017), [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist): datos y licencia MIT. Se conservan hashes de los archivos originales.
- [FAQ de Colab](https://research.google.com/colaboratory/faq.html): recursos gratuitos variables; el recorrido obligatorio funciona en CPU.
