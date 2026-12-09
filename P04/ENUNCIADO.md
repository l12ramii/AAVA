# ActionPrint: reconocer acciones a partir del movimiento

**AAVA · Tema 5**

¿Puede una imagen resumir una acción? Construirás dos huellas de un vídeo y comprobarás qué información conservan. Al terminar sabrás obtener máscaras de cambio, construir MEI/MHI, comparar representaciones y evaluar sobre personas no usadas para entrenar.

## 1. Punto de partida

Se proporcionan descarga, lectura de vídeos, muestreo, descriptor, SVM, gráficos y pruebas. Completa únicamente las cinco funciones de `componentes.py`, preferentemente desde la celda del notebook. No implementes el clasificador ni una interfaz web. Consulta el README para arrancar en CPU local o Colab Free.

Usaremos ocho acciones de **Weizmann**: `bend` (inclinarse), `jack` (saltos abriendo brazos y piernas), `jump` (saltar hacia delante con ambos pies), `pjump` (saltar en el sitio), `run` (correr), `walk` (caminar), `wave1` (saludar con una mano) y `wave2` (con ambas). Los clips ya están delimitados: hacemos clasificación, no detección temporal.

| Partición | Personas | Uso |
|---|---|---|
| train | daria, denis, eli, ido, ira | Ajustar el SVM |
| val | lena, lyova | Depurar y analizar durante el desarrollo |
| test | moshe, shahar | Evaluación final con protocolo cerrado |

Todas las tomas de una persona permanecen en la misma partición. El número exacto de vídeos se imprime al preparar los datos: algunas acciones incluyen tomas adicionales. No repartas fotogramas del mismo vídeo entre particiones. Este pequeño conjunto controlado no representa todos los escenarios reales.

## 2. Del vídeo a la huella

El lector suministrado convierte a gris, aplica suavizado gaussiano y selecciona uniformemente hasta **32 fotogramas del clip completo**. Esto normaliza su duración; los resultados no miden velocidad física. El umbral base es **15** sobre intensidades [0,255].

**T1 · Máscaras de movimiento.** Para cada pareja consecutiva, calcula `D[t] = abs(I[t+1] - I[t]) > 15`. Convierte antes de restar: con `uint8`, las diferencias negativas desbordan. Salida booleana de forma `(T−1,H,W)`.

**T2 · MEI.** Un píxel vale 1 si ha estado activo al menos una vez. Devuelve una matriz `float32` de ceros y unos. MEI resume todo el clip; no cuenta cuántas veces ocurrió el cambio.

**T3 · MHI.** Empieza con una matriz H de ceros. En cada transición:

```text
si D[t,y,x] es verdadero: H[y,x] = tau
si no:                    H[y,x] = max(H[y,x] - 1, 0)
```

Devuelve el estado final `H/tau`. En el protocolo base, **tau=31**: la ventana abarca las 31 transiciones de un clip de 32 fotogramas. Blanco significa activación más reciente; negro significa ausencia de actividad reciente. Si hay menos fotogramas, se mantiene tau=31 y se registra la limitación.

**Evidencias:** una figura `fotograma | máscara | MEI | MHI` de validación; pruebas T1–T3; explica en dos o tres frases qué diferencia hay entre cambio de intensidad y movimiento físico.

## 3. Comparar y comprender

**T4 · Conectar la representación.** Usa T1, calcula MEI y construye la plantilla solicitada (`MEI` o `MHI`). Llama al descriptor proporcionado con esa plantilla y con `MEI>0` como soporte común. Devuelve vector y plantilla. No cambies el soporte por `MHI>0`: eso alteraría también el recorte entre métodos.

El descriptor recorta el rectángulo del movimiento, centra en un cuadrado, redimensiona a 32×32 y normaliza el vector con norma L2. Una entrada sin movimiento produce vector cero. El SVM RBF usa `C=10`, `gamma='scale'`; se entrena por separado para cada representación. Se conserva la misma regla de gamma, aunque su valor numérico depende de las características de entrenamiento.

**T5 · Evaluar.** Construye la matriz de confusión con filas reales y columnas predichas. Calcula accuracy, recall por clase y balanced accuracy (media de recalls). Si una clase no tiene ejemplos, su recall es `None` y se excluye de la media; si la entrada está vacía, ambas métricas globales son `None`.

Ejecuta la comparación en validación. Revisa las pruebas antes de abrir test. Mantén **umbral=15, tau=31, 32 frames y el mismo descriptor y SVM** para la comparación obligatoria. Después activa la evaluación final en el notebook. No ajustes parámetros tras mirar test.

**Experimento de inversión.** Usa el mismo clip de validación en orden original e invertido. Las máscaras aparecen en orden inverso; la MEI debe ser idéntica. La MHI puede cambiar porque depende de la última activación de cada píxel. Un cambio pequeño o nulo también es posible. MHI no conserva la secuencia completa. No asignes automáticamente al vídeo invertido la etiqueta original ni lo añadas al test.

## 4. Finalización y entrega

Completa las tareas, comprueba ejecución desde un kernel limpio y redacta una memoria de **máximo dos páginas equivalentes** usando la plantilla. Entrega:

- Notebook ejecutado, código y requisitos; sin tareas pendientes.
- `resultados/val/` y `resultados/test/`: configuración, métricas, predicciones, figuras, manifiesto y entorno.
- Memoria con tabla MEI/MHI de test, figura de inversión y análisis de dos errores identificados. Si hay menos de dos errores, analiza los disponibles y completa con aciertos difíciles, indicándolo.

No incluyas vídeos, ZIP del dataset, entornos ni cachés. El notebook genera un ZIP de entrega; añade el propio notebook descargado y tu memoria. No necesitas PDF ni una demo en vídeo.

| Criterio | Peso |
|---|---:|
| T1: diferencias correctas y comprobaciones | 15 % |
| T2: unión temporal MEI | 10 % |
| T3: recencia, decaimiento y normalización MHI | 20 % |
| T4: conexión y comparación consistente | 15 % |
| T5: evaluación correcta | 15 % |
| Inversión temporal y análisis de errores con evidencias | 20 % |
| Reproducibilidad y claridad | 5 % |

La nota no depende de alcanzar una precisión mínima ni de que MHI supere a MEI. Las pruebas públicas comprueban casos concretos; no sustituyen la interpretación.

**Opcional:** comparar tau=8 y tau=31 en validación y explicar recencia frente a cobertura. Guarda cada configuración en una carpeta distinta. No es necesario para obtener la máxima nota.

## Fuentes

- Gorelick et al. *Actions as Space-Time Shapes*, TPAMI 2007. [Datos y publicación oficiales](https://www.wisdom.weizmann.ac.il/~vision/SpaceTimeActions.html). Descargamos los vídeos originales, no las máscaras de los autores. Esta práctica no reproduce su algoritmo ni su protocolo experimental.
- Bobick y Davis. *The Recognition of Human Movement Using Temporal Templates*, TPAMI 2001. [DOI](https://doi.org/10.1109/34.910878). Nuestra implementación usa tiempo discreto y duración normalizada.

Conserva la atribución de los datos y consulta las condiciones de la fuente para otros usos. Los paquetes de esta práctica contienen código y documentación, no redistribuyen el dataset.
