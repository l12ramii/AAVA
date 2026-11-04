# Contratos de implementación

Las fórmulas y los ejemplos resueltos de cada tarea están en los recuadros «Lo que necesitas para implementarlo» de `ENUNCIADO.md`. Aquí solo se fija qué recibe y qué devuelve cada función. El docstring de cada función repite esto con un ejemplo y los pasos sugeridos.

Los identificadores T0–T5 son tareas y los marcadores `TODO` indican los huecos concretos. Sustituye cada `raise NotImplementedError` por tu implementación y no modifiques los tests para ocultar fallos. Los nombres de las funciones y sus argumentos no se cambian. Usa solo PyTorch y NumPy (sin librerías de *metric learning*). Puedes usar bucles `for`: no se pide código vectorizado.

## T0 · Muestreo P×K (src/data.py)

`PKSampler(labels, p, k, generator, batches_per_epoch=None)`: `__init__` y `__len__` están resueltos. `__iter__` produce `len(self)` lotes. Cada lote es una **lista de P·K índices enteros**:

- P identidades **distintas**, elegidas al azar entre `self.classes`.
- K índices **distintos** de cada identidad, elegidos al azar entre `self.by_class[identidad]`.
- Agrupados por identidad: los K primeros índices son de la primera identidad, los K siguientes de la segunda, etc.
- Toda la aleatoriedad sale de `torch.randperm(..., generator=self.generator)`. No uses `random` ni `numpy.random`: el mismo generador con la misma semilla debe producir los mismos lotes.

## T1 · Distancias (src/losses.py)

`squared_distances(embeddings)`
- Recibe: tensor N×E (una fila por foto).
- Devuelve: tensor N×N con D[i, j] = ‖f_i − f_j‖² (distancia **al cuadrado**, como en FaceNet). La diagonal es 0.

## T2 · Triplet loss (src/losses.py)

`triplet_loss(embeddings, labels, margin=0.2)` (`margin` es el α del enunciado)
- Recibe: embeddings N×E, etiquetas N (número de persona de cada foto) y el margen.
- Devuelve: la pareja `(loss, {"active": float})`.
  - `loss`: tensor con un solo número, la media de ℓ = max(0, d²(a, p) − d²(a, n) + margin) sobre las anclas válidas, con el positivo **más lejano** y el negativo **más cercano** de cada ancla (*batch-hard*).
  - `active`: fracción de anclas válidas con ℓ > 0, como `float` de Python.
- Ancla válida: tiene al menos otra foto de su persona y una de otra persona en el lote. Si no hay ninguna: `ValueError`.

## T3 · ArcFace (src/losses.py)

`ArcFaceHead.forward(embeddings, labels=None)`. Ya se proporcionan `self.scale` (s), `self.margin` (m), `self.weight` (W, una fila por persona) y `self.cosine(x)`, que devuelve la tabla B×C de cos θ_j.
- Recibe: embeddings B×E y la persona correcta c de cada foto (o `None`).
- Devuelve: logits B×C. En cada fila, s·cos θ_j en todas las columnas salvo en la de c, donde va s·cos(θ_c + m). Si θ_c + m > π (equivale a cos θ_c ≤ cos(π − m)) se usa s·(cos θ_c − m·sin m).
- `labels=None` devuelve s·cos θ_j en todas (resuelto).
- No apliques softmax ni entropía cruzada: el entrenamiento llama a `F.cross_entropy(logits, labels)`.

## T4 · Verificación (src/metrics.py)

`fmr_fnmr(scores, same, tau)`
- Recibe: array con el score (coseno) de cada pareja, array de booleanos `same` (True si la pareja es de la misma persona) y el umbral τ. Se acepta si score ≥ τ.
- Devuelve: la pareja de floats `(fmr, fnmr)`. FMR = fracción de parejas con `same == False` aceptadas. FNMR = fracción de parejas con `same == True` rechazadas.

Proporcionadas: `all_pairs`, `error_rate_curves` (FMR y FNMR para todos los umbrales a la vez, para la curva DET) y `threshold_at_fmr` (el menor τ con FMR ≤ objetivo).

## T5 · Identificación (src/metrics.py)

`probe_rank(scores, correct)`
- Recibe: tensor 1D con el score del probe frente a cada persona de la galería y la posición `correct` de la persona correcta.
- Devuelve: un `int`, rango = 1 + nº de personas **incorrectas** con score ≥ `scores[correct]` (los empates cuentan en contra).

Proporcionadas: `enroll` (plantilla = media de los embeddings normalizados, normalizada otra vez), `cmc_curve` (llama a `probe_rank` para cada probe) e `identification`.

## Infraestructura proporcionada (no modificar para la entrega)

`prepare_data.py`, `extract_features.py`, `train.py`, `evaluate.py`, `analyze.py`, `src/models.py`, `src/engine.py`, `src/visualization.py` y la parte no marcada de `src/data.py`, `src/losses.py` y `src/metrics.py`.
