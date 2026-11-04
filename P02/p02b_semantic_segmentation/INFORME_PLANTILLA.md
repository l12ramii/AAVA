# Portada (una página separada)

**PetCut · AAVA · Curso 2026–2027**  
Nombre, grupo, fecha, autoría y ayuda recibida.

> Entregar `memoria/INFORME.md` y el PDF derivado `memoria/INFORME.pdf`, con el mismo contenido. Máximo cuatro páginas de contenido más portada. Insertar salto de página tras la portada al exportar. Figuras, tablas y referencias cuentan dentro de las cuatro páginas; no añadir anexos. Las evidencias ampliadas se conservan en el notebook y resultados. Se permite cualquier editor/exportador Markdown→PDF; revisar el PDF final, las imágenes y el límite de páginas. Si usas imágenes, incluye sus archivos y rutas relativas en `memoria/`.

## 1. Arquitecturas, datos y protocolo (orientación: una página)

Esquema y dimensiones FCN-lite/skips; parámetros; congelación; preprocessing y tratamiento de 255. Manifiesto, tamaños, semilla, resolución, batch, Adam/lr, dispositivos y versiones. Justifica tamaños alternativos y limitaciones.

### Esquema y dimensiones de los modelos
En esta práctica comparamos dos redes para segmentación semántica binaria (fondo frente a mascota). Ambas utilizan como encoder común una ResNet-18 preentrenada en ImageNet. Para ahorrar tiempo de cómputo y aislar el aprendizaje en la parte decodificadora, el encoder se mantiene completamente congelado (`requires_grad = False` y capas de BatchNorm en modo `eval()`).

* FCN-lite (1.026 parámetros entrenables):
  * Toma únicamente la última salida del encoder ($f_4$, de tamaño $4 \times 4$ y 512 canales para una entrada de $128 \times 128$).
  * Aplica una convolución $1 \times 1$ para pasar directamente de 512 a 2 canales ($512 \times 2 + 2 = 1.026$ parámetros).
  * Luego escala con una interpolación bilineal de $4 \times 4$ a los $128 \times 128$ píxeles originales. Como pasa de una resolución muy reducida ($4 \times 4$) directamente a la final sin etapas intermedias, las predicciones quedan muy borrosas y pierde detalles finos como patas, orejas o cola.

* SkipSegmenter (1.263.106 parámetros entrenables):
  * Recupera información espacial de las capas intermedias mediante tres bloques decodificadores (`DecoderBlock`). En cada bloque se escala la característica profunda, se concatena con la conexión de salto (skip) del encoder y se aplican dos convoluciones $3 \times 3$ con ReLU:
    1. decode3: Profunda $f_4$ ($512 \times 4 \times 4$) + Skip $f_3$ ($256 \times 8 \times 8$) $\rightarrow$ salida de $128 \times 8 \times 8$.
    2. decode2: Profunda ($128 \times 8 \times 8$) + Skip $f_2$ ($128 \times 16 \times 16$) $\rightarrow$ salida de $64 \times 16 \times 16$.
    3. decode1: Profunda ($64 \times 16 \times 16$) + Skip $f_1$ ($64 \times 32 \times 32$) $\rightarrow$ salida de $32 \times 32 \times 32$.
  * Por último, una convolución $1 \times 1$ reduce de 32 a 2 canales y un resize bilineal pasa de $32 \times 32$ a $128 \times 128$. Gracias a las conexiones skip, el modelo conserva detalles de alta resolución que mejoran mucho los bordes de la máscara.

### Datos, preprocesamiento y etiquetas
Utilizamos el dataset Oxford-IIIT Pet a través de las particiones reproducibles de `splits/default.json` (1.500 imágenes en train, 300 en val y 300 en test, seleccionadas con semilla 2026):
* Tratamiento del trimap y píxeles 255: El dataset original etiqueta los píxeles como 1 (mascota), 2 (fondo) y 3 (borde ambiguo). Nosotros los remapeamos a: 0 para fondo, 1 para mascota y 255 para el borde ambiguo. El valor 255 no es una clase más, sino una zona de incertidumbre que ignoramos tanto en la función de pérdida (`ignore_index=255` en CrossEntropy) como en el cálculo de las métricas.
* Preprocesamiento: Las imágenes se convierten a RGB, se redimensionan a $128 \times 128$ de forma bilineal y se normalizan con la media y desviación típica habituales de ImageNet. Las máscaras se redimensionan usando el vecino más próximo (nearest) para no inventar etiquetas intermedias.
* Augmentación: Solo durante el entrenamiento aplicamos un volteo horizontal aleatorio (flip) con probabilidad del 50%, aplicándolo de manera conjunta a imagen y máscara para que sigan perfectamente alineadas. En validación y test no se hace augmentación.

### Protocolo de entrenamiento y hardware
* Hiperparámetros: Optimizador Adam con learning rate de 0.001, tamaño de batch de 16, imágenes a $128 \times 128$, semilla fijada a 2026 y un presupuesto total de 20 épocas.
* Entorno: Se entrenó en local utilizando aceleración por GPU (NVIDIA GeForce RTX 3060 Laptop con CUDA), Python 3.13.15, PyTorch 2.14.1+cu126 y Torchvision 0.29.1+cu126.

Hipótesis previa y regla de parada: describe la función implementada, parámetros, justificación y dos casos de prueba. Regla común a ambos modelos; explica el presupuesto orientativo y cualquier ampliación/interrupción/reanudación.

* Hipótesis: Esperamos que el modelo con skips consiga bastante mejor mIoU y menor pérdida que FCN-lite gracias a que puede usar tanto el contexto global como los bordes finos de las capas bajas. Al tener muchos más parámetros (1,26M frente a 1.026), aprenderá más rápido y se estabilizará antes, por lo que la regla de parada temprana probablemente lo detendrá antes de gastar las 20 épocas. FCN-lite, al ser tan simple, irá mejorando poco a poco y es más probable que agote el presupuesto.
* Regla de parada (`src/stopping.py` y `stopping.json`):
  * Implementamos un criterio de early stopping que vigila la pérdida de validación (`monitor="val"`).
  * Parámetros: paciencia de 5 épocas (`patience: 5`), mejora mínima de `min_delta: 1e-5` y un mínimo de 5 épocas iniciales (`min_epochs: 5`). Si en 5 épocas consecutivas la pérdida de validación no mejora al menos `1e-5` respecto a la mejor vista hasta ese momento, el entrenamiento se detiene devolviendo `(True, motivo)`.
* Casos de prueba (`tests/test_contracts.py`):
  1. Caso continuación: Le pasamos un historial de 10 épocas donde la pérdida va bajando continuamente $\rightarrow$ devuelve `(False, "")`.
  2. Caso parada: Le pasamos un historial donde la pérdida se estanca durante 10 épocas seguidas $\rightarrow$ devuelve `(True, motivo no vacío)`.
* Resultado del entrenamiento: Siguiendo este mismo criterio común, FCN-lite agotó las 20 épocas completas porque su pérdida seguía disminuyendo ligeramente, mientras que el modelo Skips se detuvo en la época 15 tras 5 épocas sin superar su mejor pérdida de validación (0.080773, conseguida en la época 10).

| Modelo | Parámetros entrenables | Épocas completadas | Época elegida por validación | Motivo de parada | Tiempo de entrenamiento |
|---|---:|---:|---:|---|---:|
| FCN-lite | 1026 | 20 | 16 | Presupuesto total de épocas alcanzado | 133.4s |
| Skips | 1263106 | 15 | 14 | Parada temprana: la pérdida de val no disminuyó al menos 1e-05 durante 5 épocas consecutivas (mejor: 0.080773). | 106.7s |

## 2. Comparación final de modelos (orientación: una página)

**Test a resolución de entrada**, cerrado el protocolo. Incluye curvas compactas e interpreta evolución, errores y límites; no atribuyas causalmente la mejora solo a skips.

### Evaluación sobre el conjunto de test
Una vez concluido el entrenamiento y seleccionados los mejores pesos según el mIoU de validación (época 16 para FCN-lite y época 14 para Skips), evaluamos ambos modelos sobre las 300 imágenes del conjunto de test a resolución 128x128. Las métricas se calculan a partir de la matriz de confusión global acumulada sobre todos los píxeles válidos (excluyendo el borde ambiguo con etiqueta 255):

| Modelo | IoU fondo | IoU mascota | mIoU | Pixel accuracy |
|---|---:|---:|---:|---:|
| FCN-lite | 0.7520 | 0.5321 | 0.6420 | 0.8065 |
| Skips | 0.9599 | 0.9199 | 0.9399 | 0.9725 |

### Interpretación de resultados y evolución
* Disparidad entre pixel accuracy e IoU: En FCN-lite la exactitud por píxel alcanza un 80.65%, lo que a primera vista podría parecer un resultado aceptable. Sin embargo, su IoU para la clase mascota se queda en un modesto 53.21%. Esto ocurre porque en casi todas las fotos el fondo ocupa la mayor parte de la superficie; predecir fondo con facilidad infla la exactitud global. Por eso el IoU y el mIoU son métricas mucho más representativas y exigentes para segmentación.
* Comportamiento de FCN-lite: Al proyectar directamente desde la última etapa de la red (mapa de 4x4) hasta 128x128 mediante interpolación bilineal, el modelo localiza la zona general donde está el animal pero es incapaz de recuperar siluetas nítidas, patas u orejas, produciendo máscaras redondeadas y con bordes imprecisos.
* Comportamiento de SkipSegmenter: Alcanza un mIoU de 93.99% y un IoU de mascota del 91.99%, superando a FCN-lite en casi 30 puntos de mIoU. La recuperación progresiva de información a través de los tres bloques de fusión permite combinar el contexto semántico profundo con la alta resolución espacial de las primeras capas.
* Cautela en la atribución causal: La gran diferencia de rendimiento entre ambos no se debe exclusivamente a la presencia de las conexiones skip. El decodificador con skips introduce además múltiples convoluciones intermedias y cuenta con más de 1.26 millones de parámetros entrenables frente a los 1.026 de FCN-lite.

## 3. Experimento de inferencia (orientación: una página)

**30 imágenes fijas de validación, GT original**, sin nuevos entrenamientos. Métodos A: resize logits→argmax; B: argmax→nearest. Identifica el subconjunto y justifica mantenerlo común. No mezcles estas métricas con las de test a 128×128.

### Configuración del experimento
Para este análisis utilizamos los mismos checkpoints entrenados (`best.pt`) y los evaluamos sobre un subconjunto fijo de 30 imágenes de validación definido en `splits/inference.json`. La evaluación se realiza directamente contra el trimap a su resolución original (sin reescalar el ground truth y excluyendo la etiqueta 255), acumulando la matriz de confusión global. Mantener exactamente las mismas 30 imágenes fijas garantiza que cualquier variación en métricas o tiempos se deba únicamente a la arquitectura o a la estrategia de inferencia.

Se comparan dos métodos de inferencia:
* Método A (`predict_mask`): La red produce logits a 128x128, se interpolan de forma bilineal (`align_corners=False`) al tamaño original de la imagen y después se aplica argmax sobre los canales.
* Método B (`predict_mask_labels`): Se obtiene el argmax directamente a la resolución de la red (128x128) y la máscara de etiquetas discretas resultante se escala al tamaño original mediante interpolación por el vecino más próximo (nearest).

| Modelo | Método | IoU fondo | IoU mascota | mIoU | Accuracy | Fracción válida diferente A/B | Segundos/imagen |
|---|---|---:|---:|---:|---:|---:|---:|
| FCN-lite | A | 0.7317 | 0.5391 | 0.6354 | 0.7958 | 0.0027 | 0.0465 s |
| FCN-lite | B | 0.7317 | 0.5391 | 0.6354 | 0.7958 | 0.0027 | 0.0236 s |
| Skips | A | 0.9302 | 0.8748 | 0.9025 | 0.9531 | 0.0018 | 0.0493 s |
| Skips | B | 0.9299 | 0.8742 | 0.9020 | 0.9528 | 0.0018 | 0.0266 s |

Incluye una comparación visual compacta de ambos modelos y explica coincidencias/diferencias, coste y límites de la medida temporal. El valor de diferencia A/B se repite en las dos filas del mismo modelo.

### Análisis de resultados, diferencias A/B y coste computacional
* Coincidencia entre métodos A y B: Los resultados cuantitativos entre interpolar logits (Método A) o etiquetas (Método B) son prácticamente idénticos en ambos modelos. La fracción de píxeles válidos donde discrepan las predicciones es mínima. Esto demuestra que la gran mayoría de píxeles interiores están clasificados con alta confianza y las discrepancias se concentran exclusivamente en el contorno inmediato de la silueta.
* Ventaja cualitativa del Método A frente al B: Aunque la diferencia numérica global en IoU es casi imperceptible en la tabla, visualmente el Método A produce bordes mucho más suaves y naturales. El Método B, al aplicar interpolación nearest sobre una cuadrícula discreta de 128x128, genera bordes pixelados y con efecto de escalera al llevarlos al tamaño real de la foto. Por esta razón, el Método A es el seleccionado para la aplicación interactiva PetCut.
* Comparación de tiempos y coste: El Método B es aproximadamente el doble de rápido que el Método A (unos 24-27 ms/imagen frente a 46-49 ms/imagen en CPU). Esto se debe a que interpolar 2 canales de valores float32 continuos al tamaño original de la foto requiere significativamente más operaciones que escalar una matriz 2D de etiquetas uint8 con nearest.
* Límites de la medida temporal: Los tiempos reportados se midieron en CPU tras una pasada inicial de calentamiento e incluyen preprocesamiento, inferencia de la red e interpolación final (excluyendo lectura de disco). Deben tomarse como una referencia comparativa relativa y no como un benchmark de producción estricto, ya que dependen de la carga del procesador y de las dimensiones concretas de cada imagen del subconjunto.
* Métricas frente a test: Estas métricas sobre las 30 imágenes de validación a resolución original no son directamente comparables con las de la Tabla 2 (test a 128x128), ya que evalúan un subconjunto más reducido, con distribuciones de aspecto variables y contra un ground truth nativo sin deformación previa.

## 4. Errores, demo local y conclusión (orientación: una página)

Figura 4×4 de test: original/GT/FCN/skips, dos éxitos y dos fallos (o mejores/peores). IDs y criterio de selección; causas plausibles y qué queda excluido por 255. Pruebas sobre dos fotos externas en Gradio local CPU, efectos verificados, referencia a capturas y notebook, tamaño/orientación y limitaciones. Responde a la hipótesis inicial con evidencias. Incluye fuentes y derechos de imágenes.

![Análisis de errores y aciertos en test](memoria/imagenes/test_4x4_analisis.png)

### Análisis de éxitos y fallos en test (figura 4x4)
A partir del análisis cuantitativo de `per_image.csv` en el conjunto de test, seleccionamos cuatro casos representativos (Original, Ground Truth, FCN-lite y SkipSegmenter) para estudiar el comportamiento cualitativo de ambos modelos:

* Éxito 1 (ID: `Russian_Blue_64`):
  * Métricas: FCN IoU = 0.7554, Skip IoU = 1.0000.
  * Análisis: Ambos modelos detectan al animal sobre un fondo contrastado, pero FCN-lite produce un contorno hinchado y pierde las orejas y el hocico fino del gato. SkipSegmenter segmenta con absoluta precisión las orejas puntiagudas y el perfil de la cabeza.
* Éxito 2 (ID: `pug_7`):
  * Métricas: FCN IoU = 0.0000, Skip IoU = 1.0000.
  * Análisis: Es el caso de mayor disparidad del test. FCN-lite no llega a segmentar al animal (IoU = 0). En cambio, SkipSegmenter reconstruye la silueta completa.
* Fallo 1 (ID: `keeshond_7`):
  * Métricas: FCN IoU = 0.0000, Skip IoU = 0.0000.
  * Análisis: Fallo conjunto de ambas redes. Corresponde donde el perro posee un pelaje muy oscuro y además ocupa la mayor parte de la imagen ya que es un primer plano. Al faltar contraste cromático y bordes definidos, ninguno de los dos modelos es capaz de separar el sujeto del entorno.
* Fallo 2 (ID: `miniature_pinscher_51`):
  * Métricas: FCN IoU = 0.1347, Skip IoU = 0.4097.
  * Análisis: Imagen compleja donde el animal está vestido con algo de ropa en un sofá. Aunque Skip mejora a FCN (0.41 vs 0.13), pierde parte de las patas finas y genera falsos positivos en el suelo.
* Papel del borde ambiguo (etiqueta 255): Los píxeles de transición alrededor del pelaje (mostrados en magenta en el GT) se excluyen de la evaluación. Esto evita penalizar a los modelos en pelos sueltos o transiciones graduales donde ni siquiera un anotador humano puede trazar un límite binario exacto con total certeza.

### Pruebas con fotos externas en Gradio local (CPU)
Para verificar la capacidad de generalización fuera del dataset de entrenamiento, se ejecutó la aplicación interactiva PetCut (`python app.py`) en local sobre CPU utilizando el modelo `results/skip/best.pt`. Se evaluaron dos capturas de prueba con imágenes externas:

![Primera prueba en Gradio: recorte regular](memoria/imagenes/demo_captura1.png)

![Segunda prueba en Gradio: recorte satisfactorio](memoria/imagenes/demo_captura2.png)

* Primera captura (`memoria/imagenes/demo_captura1.png`): El modelo recorta regular. Al tratarse de una escena con un fondo más complejo y elementos que interfieren en el contorno del animal, la máscara pierde parte de la definición en los bordes y deja zonas intermedias con ciertas imprecisiones.
* Segunda captura (`memoria/imagenes/demo_captura2.png`): El modelo recorta bien. La silueta de la mascota queda claramente identificada y delimitada, permitiendo aplicar el efecto sobre el fondo de manera limpia y sin artefactos apreciables.
* Comportamiento de los efectos y limitaciones: Se verificó el funcionamiento de los modos de edición (desenfoque, color de fondo, escala de grises y sticker). La inferencia mediante el Método A (`predict_mask`) asegura transiciones suaves sin bordes pixelados. No obstante, las principales limitaciones surgen cuando el animal presenta poses forzadas, oclusiones parciales o fondos con tonalidades similares al pelaje. Las imágenes utilizadas son de uso personal/libre para la demostración docente.

### Conclusión y respuesta a la hipótesis inicial
Los resultados experimentales confirman plenamente la hipótesis de partida:
1. La arquitectura con conexiones de salto supera de forma rotunda a FCN-lite (+29.79 puntos en mIoU de test y +38.78 puntos en IoU de mascota), pasando de una segmentación meramente aproximada a recortes nítidos aptos para edición fotográfica.
2. La hipótesis sobre la regla de parada también se verificó: FCN-lite agotó el presupuesto de 20 épocas debido a su aprendizaje lento y capacidad limitada, mientras que SkipSegmenter alcanzó su óptimo en la época 14 y activó el criterio de parada temprana en la 15 al estancarse la pérdida de validación durante 5 épocas consecutivas.
