# Práctica 3 · FaceMatch

**Asignatura: AAVA · Curso 2026–2027**  
**Aprendizaje métrico para verificación e identificación facial: Triplet loss frente a ArcFace**  
Trabajo autónomo durante dos semanas. Requisitos previos: manejo básico de PyTorch.

## Reto

Un sistema de identificación sigue el esquema **imagen → descriptor → comparación → decisión**, y la representación determina qué significa «parecido». FaceNet (**triplet loss**) aprende ese espacio con **ternas** (misma identidad cerca, distinta lejos). **ArcFace** lo aprende con un **margen angular** respecto a un vector por identidad. 

¿Qué cambia realmente al usar una u otra pérdida?

Para que la comparación sea limpia, **solo vamos a cambiar la pérdida**. El extractor (DINOv2, una red preentrenada que se usa congelada), la cabeza que produce el embedding, los datos, los lotes, el optimizador y la semilla son los mismos. Debes explicar el resultado aunque la pérdida más moderna no gane, o gane por poco.

**No necesitas GPU.** Entrenar una red pasando imágenes completas en cada época sería lento en CPU. Aquí el extractor no se entrena: sus características se calculan **una sola vez** (entre 5 y 15 minutos en CPU). Lo que se entrena es una cabeza pequeña sobre vectores de 384 números, y cada entrenamiento tarda segundos. Linux local es suficiente aunque Colab también sirve.

## Qué hay que entregar

Un único ZIP con raíz `P3_FaceMatch/` que contenga:

| Qué | Dónde | Contenido |
|---|---|---|
| **Notebook** | `practica.ipynb` | Ejecutado en orden, con salidas, y con las respuestas a **P1–P4** en sus celdas «Respuesta». |
| **Informe** | `memoria/INFORME.md` y `memoria/INFORME.pdf` | `INFORME_PLANTILLA.md` rellenada con las tablas y las respuestas a **P5–P9**. Máximo cuatro páginas más portada. |
| **Código** | `src/` y el resto de `.py` | T0–T5 completas. Todas las pruebas pasan. |
| **Resultados** | `results/` | Lo genera el notebook: una carpeta por entrenamiento, más `eval_val/`, `eval_test/` y `analysis_test/`. |
| **Partición y entorno** | `splits/default.json`, `environment.txt` | Los genera el notebook. |

No incluyas `data/`, `features/` (se regeneran), `.venv` ni cachés. El README da la orden `zip` exacta.

**Dónde se responde cada pregunta:**

- **P1–P4 (📓 notebook):** sobre la implementación y los cálculos a mano. Se responden en la celda «Respuesta» que va justo después del código. La pregunta está copiada en esa celda.
- **P5–P9 (📄 informe):** tablas de resultados y análisis. Están copiadas, con su hueco, en `INFORME_PLANTILLA.md`.

## Qué se proporciona y qué haces tú

| Proporcionado | Lo completas tú |
|---|---|
| Descarga de LFW, partición por personas, recorte de la cara | **T0**: lotes P×K (`src/data.py`) |
| Extractor DINOv2 congelado y extracción de características | **T1**: distancias y **T2**: triplet loss (`src/losses.py`) |
| Cabeza de embedding (MLP + normalización) | **T3**: ArcFace (`src/losses.py`) |
| Bucle de entrenamiento y selección por validación | **T4**: FMR y FNMR, **T5**: rango de un probe (`src/metrics.py`) |
| Evaluación y todas las figuras | Experimentos y análisis |

Los huecos están marcados con `TODO T0_…` a `TODO T5_…`. `CONTRATOS.md` indica qué recibe y devuelve cada función. Implementa las pérdidas con PyTorch, sin librerías externas de *metric learning*.

Cada sección tiene un recuadro **«Lo que necesitas para implementarlo»** con lo necesario para programar cada método: la fórmula exacta y los valores que usan los artículos originales (citados al final). Cada recuadro incluye además un ejemplo pequeño resuelto a mano. Las pruebas (`tests/`) comprueban tu código con ese mismo ejemplo, así que si lo entiendes sabrás qué debe salir.

---

## 1. Datos y lotes P×K (10 %)

Usamos **LFW-funneled** (*Labeled Faces in the Wild*: 13 233 fotos de 5 749 personas, con la cara aproximadamente alineada). `prepare_data.py` lo descarga y crea `splits/default.json`:

- **Test:** 300 personas. **Validación:** otras 200. **Train:** el resto de personas con al menos 4 fotos. 
- **Ninguna persona aparece en dos particiones.**
- Como máximo 40 fotos por persona en train y 10 en val/test.
- Se recorta la región de la cara. En entrenamiento se aplica un volteo horizontal aleatorio.

`extract_features.py` pasa cada foto (y su versión volteada) por el extractor y guarda un vector de 384 números por foto. Todos los experimentos usan ese mismo fichero.

El extractor es **DINOv2** (versión pequeña, ViT-S/14), una red de Meta que aprendió a describir imágenes a partir de millones de fotos **sin etiquetas**. No se entrenó para reconocer caras ni sabe quién es nadie: es un descriptor genérico que aquí no se modifica. La primera vez se descarga automáticamente (≈85 MB).

**T0.** Completa `PKSampler` en `src/data.py`: cada lote tiene **P personas distintas × K fotos distintas** de cada una (por defecto 16 × 4 = 64).
> **Lo que necesitas para implementarlo.** Este tipo de lote lo proponen Hermans et al. (2017) para entrenar con triplet loss (sección 2). ArcFace no lo necesita, pero usa los mismos lotes para que la comparación sea justa.
>
> Implementación: elige P personas con `torch.randperm(nº de personas, generator=self.generator)[:P]` y, de cada una, K fotos con otro `randperm`.

📓 **P1.**

- **a)** ¿Por qué las personas de test no pueden aparecer en train?
- **b)** ¿Por qué la triplet loss necesita lotes P×K? ¿Qué pasaría con K = 1?

## 2. Triplet loss (15 %)

> **Lo que necesitas para implementarlo.** FaceNet (Schroff et al., 2015) es el sistema de reconocimiento facial de Google que introdujo esta pérdida.
>
> **1. La terna.** Son tres fotos:
> - **ancla** (*anchor*): una foto de Ana.
> - **positivo**: otra foto de Ana.
> - **negativo**: una foto de Luis.
>
> La red convierte cada foto en un embedding de norma 1: f(a), f(p) y f(n). Llamamos d²(a, p) = ‖f(a) − f(p)‖² a la distancia al cuadrado entre ancla y positivo (FaceNet usa distancias al cuadrado), y d²(a, n) a la de ancla y negativo.
>
> **2. La condición.** Queremos que la ancla esté más cerca de su positivo que de su negativo, con un margen α de sobra:
>
> d²(a, p) + α ≤ d²(a, n)
>
> **3. La pérdida** mide cuánto le falta a la terna para cumplirla (se obtiene pasando d²(a, n) al otro lado):
>
> ℓ(a, p, n) = max(0, d²(a, p) − d²(a, n) + α)
>
> FaceNet usa **α = 0.2**. Una terna que ya se cumple (ℓ = 0) no enseña nada. Si no se cumple, al entrenar se acerca la otra foto de Ana y se aleja la de Luis.
>
> **4. Qué ternas usar.** En un lote de 64 fotos se pueden formar miles de ternas, y la mayoría ya se cumplen solas: una foto de Ana y una de un señor mayor con barba ya están lejos. FaceNet señala que hay que elegir ternas difíciles. Usamos ***batch-hard*** (Hermans et al., 2017): **cada foto del lote hace de ancla**, y se le asigna como positivo la foto **de su misma persona más lejana** y como negativo la **de otra persona más cercana**. La pérdida del lote es la media de ℓ sobre todas las anclas. Un ancla sin otra foto de su persona en el lote no cuenta. La **fracción activa** es la proporción de anclas con ℓ > 0, las que todavía enseñan algo.
>
> **5. Ejemplo resuelto** (embeddings de 1 dimensión para calcularlo a mano): f = [0, 2, 1.5, 4], personas [A, A, B, B], α = 0.5.
>
> | Ancla | Positivo más lejano: d²(a, p) | Negativo más cercano: d²(a, n) | ℓ |
> |---|---|---|---|
> | 0 | 2: 4 | 1.5: 2.25 | 4 − 2.25 + 0.5 = 2.25 |
> | 2 | 0: 4 | 1.5: 0.25 | 4.25 |
> | 1.5 | 4: 6.25 | 2: 0.25 | 6.5 |
> | 4 | 1.5: 6.25 | 2: 4 | 2.75 |
>
> Pérdida = 15.75 / 4 = **3.9375** y fracción activa = 1.
>
> Como los embeddings tienen norma 1, d²(a, b) = 2 − 2·cos(f(a), f(b)): distancia pequeña equivale a coseno alto. Por eso la triplet puede entrenar con distancias y la evaluación (sección 4) usar el coseno.

**Qué implementas.** Para buscar el positivo más lejano y el negativo más cercano de cada ancla hacen falta las distancias de cada foto a todas las demás, así que el cálculo se divide en dos funciones:

- **T1 · `squared_distances`:** la tabla D (64 × 64) con D[i, j] = d²(i, j) entre la foto i y la foto j del lote. En el ejemplo, la fila de la foto 0 es [0, 4, 2.25, 16]. `torch.cdist(f, f)` ya da la distancia de cada foto a todas las demás, solo falta elevarla al cuadrado.
- **T2 · `triplet_loss`:** recorre las fotos del lote con un bucle `for`, cada una hace de ancla. Para cada ancla mira su fila de D: el positivo más lejano es el **mayor** valor entre las fotos de su misma persona (sin contarse a sí misma) y el negativo más cercano el **menor** entre las fotos de otra persona. Aplica la fórmula de ℓ, guarda el resultado y, al acabar el bucle, haz la media y calcula la fracción activa. El docstring de la función tiene los pasos.

📓 **P2.** Repite a mano el ejemplo con α = 0.2: indica qué positivo y qué negativo elige cada ancla y comprueba que la pérdida coincide con la que imprime tu código.

## 3. ArcFace (15 %)

> **Lo que necesitas para implementarlo.** ArcFace la proponen Deng et al. (2019).
>
> **1. La idea, comparada con la triplet.** Las dos pérdidas piden lo mismo, «más cerca de lo de mi persona que de lo de otra, con margen», pero comparan cosas distintas:
> - Triplet: una foto se compara con **otras fotos**. Tiene que estar más cerca de otra foto de su persona que de una foto de otra persona.
> - ArcFace: una foto se compara con **un representante de cada persona**. Tiene que estar más cerca del representante de su persona que del de cualquier otra.
>
> **2. Los representantes.** Numeramos las personas de train 1, 2, …, j, … (unas 400). **j es solo el número de una persona y W_j es su representante**, un vector del mismo tamaño que el embedding que la red aprende a la vez que el embedding. Todos juntos forman la matriz W, con una fila por persona. Al número de la persona a la que pertenece la foto lo llamamos **c** (persona *correcta*).
>
> **3. Ángulos en vez de distancias.** El embedding f de la foto y cada W_j se normalizan a longitud 1. Así solo importa hacia dónde apuntan, y la cercanía se mide con el **ángulo θ_j** entre la foto y el representante j. El producto f·W_j es directamente cos θ_j. La condición de ArcFace queda:
>
> θ_c + m < θ_j  para toda persona j ≠ c
>
> **4. La pérdida.** ArcFace convierte esa condición en una clasificación con una clase por persona. A cada persona j le da una puntuación (*logit*) s·cos θ_j, salvo a la correcta c, a cuyo ángulo le suma el margen: s·cos(θ_c + m). Con esas puntuaciones calcula la probabilidad de la persona correcta (softmax) y la pérdida es la entropía cruzada:
>
> ℓ = −ln [ e^{s·cos(θ_c + m)} / ( e^{s·cos(θ_c + m)} + Σ_{j ≠ c} e^{s·cos θ_j} ) ]
>
> Lo de dentro del corchete es la probabilidad que el modelo da a la persona correcta. ℓ es pequeña cuando esa probabilidad se acerca a 1.
> - **m** (margen angular): el artículo usa 0.5 rad ≈ 28.6°. Con m = 0 no hay margen y queda una clasificación normal sobre ángulos.
> - **s** (escala): un multiplicador fijo. Los cosenos están entre −1 y 1 y, sin escalar, la softmax no llega a dar probabilidades altas ni a una foto bien colocada. El artículo usa s = 64 con decenas de miles de personas. Aquí, con unas 400, usamos s = 16. No hay que tocarlo.
>
> **5. Ejemplo resuelto (sin margen).** W_1 = (1, 0), W_2 = (0, 1). La foto es de la persona 1 (c = 1) y su embedding forma 30° con W_1 y 60° con W_2, con s = 10 y m = 0.
>
> puntuaciones = (10·cos 30°, 10·cos 60°) = (8.66, 5.00) → p(persona 1) = e^8.66 / (e^8.66 + e^5.00) = 0.975 → ℓ = −ln 0.975 = 0.025.
>
> **En test** se comparan embeddings entre sí con el coseno, igual que con triplet.

**Qué implementas.**

- **T3 · `ArcFaceHead.forward`:** devuelve solo las puntuaciones (logits). La entropía cruzada la aplica el entrenamiento con `F.cross_entropy`. `self.cosine(...)` ya te da la tabla con todos los cos θ_j (una fila por foto, una columna por persona). Haz una copia de esa tabla y recorre las fotos con un bucle `for`: en cada fila cambia **solo la casilla de la persona correcta c**, cos θ_c por cos(θ_c + m). Al final multiplica todo por s.
- Para calcular cos(θ_c + m) sin `acos`: sin θ = √max(0, 1 − cos²θ) y cos(θ + m) = cos θ·cos m − sin θ·sin m.
- Caso límite: si θ_c + m > π (equivale a cos θ_c ≤ cos(π − m)), cos(θ_c + m) volvería a crecer. En ese caso usa cos θ_c − m·sin m, como en el código de los autores.

📓 **P3.**

- **a)** Repite a mano el ejemplo con m = 0.5 (logits, p(persona 1) y pérdida) y compáralo con lo que imprime tu código.
- **b)** La foto sigue estando más cerca de W_1 que de W_2, o sea, bien clasificada. ¿Por qué con m = 0.5 la pérdida ya no es casi cero, como con m = 0? Al entrenar, la red intentará bajar esa pérdida: ¿qué les pasará a las fotos de una misma persona respecto a su representante W_c?
- **c)** ¿Por qué W no se puede usar para comparar caras en test?

## 4. Métricas de verificación e identificación (15 %)

**T4.** `fmr_fnmr`: FMR y FNMR para un umbral τ. **T5.** `probe_rank`: el rango de un probe. Lo demás (elegir τ, enrolar, la CMC y las curvas) ya está hecho y usa tus dos funciones.

> **Lo que necesitas para implementarlo.**
> - **Score y decisión:** el score es el coseno entre embeddings y se acepta si score ≥ τ. FMR(τ) es la fracción de pares de personas distintas aceptados y FNMR(τ) la de pares de la misma persona rechazados.
> - **Curva DET:** si se calculan FMR y FNMR para todos los τ posibles y se dibuja cada pareja (FMR, FNMR), sale la curva DET. Cada punto de la curva es un τ distinto. La calcula `error_rate_curves` (ya hecha), que hace la misma cuenta que tu `fmr_fnmr` para todos los umbrales a la vez.
> - **Punto de operación:** se fija el FMR tolerable (aquí 1 %) y se elige el **menor** τ con FMR(τ) ≤ 1 %, que es el que menos pares de la misma persona rechaza (`threshold_at_fmr`, ya hecha). Ese τ se fija en validación y se aplica sin cambios en test.
> - **Enrolamiento:** la plantilla de una persona es la media de sus embeddings, normalizada otra vez (`enroll`, ya hecha).
> - **CMC:** el rango de un probe es la posición de su persona en la galería ordenada por score. Los empates cuentan en contra: rango = 1 + nº de plantillas incorrectas con score ≥ el de la correcta (esto es `probe_rank`). CMC(k) es la fracción de probes con rango ≤ k (`cmc_curve`, ya hecha). El **rango-1** es CMC(1): la fracción de probes cuya persona sale la primera.
>
> **Ejemplo resuelto.** Scores [0.9, 0.8, 0.3, 0.6, 0.2, 0.1], donde los tres primeros son pares de la misma persona. Con τ = 0.5 se acepta el 0.6 (FMR = 1/3) y se rechaza el 0.3 (FNMR = 1/3). El menor τ con FMR = 0 es 0.8.
>
> Para la CMC: con galería [A, B, C] y scores [0.9, 0.1, 0.2] (probe A), [0.5, 0.4, 0.6] (probe B) y [0.3, 0.7, 0.7] (probe C), los rangos son 1, 3 y 2 (empate), y CMC = [1/3, 2/3, 1].

La evaluación (proporcionada) usa todos los pares de fotos para verificación. Para identificación, la primera foto de cada persona forma la galería y el resto son probes.

📓 **P4.**

- **a)** Con los scores del ejemplo, calcula a mano FMR y FNMR para τ = 0.25 y τ = 0.7 y compáralos con tu código.
- **b)** ¿Por qué τ se elige en validación y no en test?

## 5. Comparación principal (15 %)

El notebook entrena las dos pérdidas con la configuración por defecto: 40 épocas, Adam con lr 1e-3, embedding de 128, lotes 16 × 4, triplet con α = 0.2 y ArcFace con s = 16 y m = 0.5. En cada época mide en validación el **FNMR a FMR = 1 %** y guarda la mejor época. Después evalúa en validación tres modelos:

- **`extractor`** (el *baseline*): las características de DINOv2 tal cual, sin entrenar nada. Indica lo bien que reconoce caras un descriptor genérico.
- **`triplet`** y **`arcface`**: la misma cabeza entrenada con cada pérdida.

Comparar `extractor` con las otras dos dice qué aporta entrenar. Comparar `triplet` con `arcface` dice qué aporta cada pérdida.

📄 **P5.** Completa la tabla de validación.

- **a)** Con los histogramas de scores (misma persona / personas distintas): ¿qué aporta entrenar la cabeza frente al baseline `extractor`?
- **b)** ¿Qué pérdida separa mejor las dos distribuciones?
- **c)** Comenta las curvas de entrenamiento: la fracción activa en triplet y el ángulo medio a W_c en ArcFace.

## 6. Jugar con los hiperparámetros (15 %)

El notebook entrena cuatro configuraciones más (segundos cada una):

- **Triplet:** α ∈ {0.1, 0.2, 0.4}.
- **ArcFace:** m ∈ {0, 0.2, 0.5}, con s = 16.

Para cada pérdida se elige la configuración con **menor FNMR de validación a FMR = 1 %** (en empate, mayor rango-1). El notebook lo hace automáticamente. Test no se usa para elegir.

📄 **P6.** Completa la tabla de validación con las seis ejecuciones.

- **a)** ¿Qué efecto tiene α en triplet?
- **b)** ¿Qué ocurre en ArcFace con m = 0 frente a m > 0?
- **c)** Cada configuración se elige por su FNMR de validación a FMR = 1 %. ¿Por qué ese criterio y no, por ejemplo, la pérdida de entrenamiento más baja?
- **d)** ¿Qué configuración ha quedado elegida para cada pérdida?

## 7. Test final y análisis (15 %)

Con las configuraciones elegidas, el notebook evalúa **una sola vez** en test y genera la recuperación top-5 de los probes que elijas y una proyección 2D (t-SNE) de los embeddings.

📄 **P7.** Completa la tabla de test.

- **a)** Compara el FMR real en test con el 1 % objetivo y explica la diferencia.
- **b)** Incluye las curvas DET y CMC de test y comenta al menos una de las dos.

📄 **P8.** Elige **dos aciertos y dos fallos** con `per_probe.csv` e incluye su recuperación top-5.

- **a)** Explica causas plausibles de los fallos: pose, luz, gafas, edad, mal recorte, etc.
- **b)** ¿Fallan los dos modelos en los mismos casos?

📄 **P9.** Conclusión.

- **a)** ¿Qué cambia al usar triplet o ArcFace?
- **b)** ¿Qué **no** puedes concluir con estos datos?

---

## Calendario

**Semana 1:** T0–T5 con las pruebas superadas, descarga, extracción y P1–P4.  
**Semana 2:** experimentos, test, análisis e informe (P5–P9).  

## Rúbrica

| Sección | 1 Datos y T0 | 2 Triplet | 3 ArcFace | 4 Métricas | 5 Comparación | 6 Hiperparámetros | 7 Test y análisis |
|---|---:|---:|---:|---:|---:|---:|---:|
| Peso | 10 % | 15 % | 15 % | 15 % | 15 % | 15 % | 15 % |

En las secciones 1–4 se valoran el código (las pruebas) y P1–P4. En las 5–7, las tablas, las figuras y la explicación.


## Fuentes

- G. B. Huang et al., *Labeled Faces in the Wild*, UMass Amherst TR 07-49, 2007. Versión *funneled*: Huang, Jain y Learned-Miller, ICCV 2007.
- F. Schroff, D. Kalenichenko y J. Philbin, *FaceNet: A Unified Embedding for Face Recognition and Clustering*, CVPR 2015. Triplet loss, distancias al cuadrado y α = 0.2 (sec. 3).
- A. Hermans, L. Beyer y B. Leibe, *In Defense of the Triplet Loss for Person Re-Identification*, arXiv:1703.07737, 2017. Batch-hard y lotes P×K.
- J. Deng, J. Guo, N. Xue y S. Zafeiriou, *ArcFace: Additive Angular Margin Loss for Deep Face Recognition*, CVPR 2019.
- M. Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision*, TMLR 2024. Extractor congelado ([código y pesos](https://github.com/facebookresearch/dinov2)).
