# Portada (una página separada)

**FaceMatch · AAVA · Curso 2026–2027**  
- Nombre: Ildefonso Ramos Millón
- Grupo: 4º Ingeniería Informática UCO, especialidad Computación
- Fecha: 11/11/26
- Ayuda recibida: Gemini
> Entrega `memoria/INFORME.md` y el PDF derivado `memoria/INFORME.pdf`, con el mismo contenido. Máximo cuatro páginas más portada. Tablas y figuras cuentan dentro de las cuatro páginas.
>
> Este informe responde **P5–P9**. P1–P4 se responden en el notebook.
>
> Las tablas salen de los `comparison.csv` y de la tabla de ejecuciones que muestra el notebook. Las figuras están en `results/`: copia a `memoria/` las que uses y enlázalas con rutas relativas, por ejemplo `![histogramas](histograms_val.png)`. No incluyas fotos tuyas ni de terceros.

## Datos

| Partición | Personas | Fotos | Pares misma persona | Pares personas distintas |
|---|---:|---:|---:|---:|
| Train | 427 | 3932 | — | — |
| Val | 200 | 749 | 1672 | 278454 |
| Test | 300 | 1152 | 2558 | 660418 |

Los pares de val y test están en las columnas `pares_misma` y `pares_distintas` de `comparison.csv`. Las personas y fotos de cada partición las imprime `prepare_data.py`.

## P5. Comparación principal en validación

**P5.** Completa la tabla de validación.

- **a)** Con los histogramas de scores (misma persona / personas distintas): ¿qué aporta entrenar la cabeza frente al baseline `extractor`?
- **b)** ¿Qué pérdida separa mejor las dos distribuciones?
- **c)** Comenta las curvas de entrenamiento: la fracción activa en triplet y el ángulo medio a W_c en ArcFace.

| Modelo | Época elegida | τ | FNMR a FMR = 1 % | Rango-1 |
|---|---:|---:|---:|---:|
| Extractor (sin entrenar) | — | 0.4738| 0.7572| 0.2077|
| Triplet (α = 0.2) | 22| 0.6896| 0.5263| 0.3370|
| ArcFace (s = 16, m = 0.5) |23 |0.3385 | 0.5455| 0.3461|

*Respuesta:*

- a) En el extractor, las dos distribuciones están muy solapadas porque DINOv2 no fue entrenado para caras, provocando un error enorme de falsos rechazos (FNMR = 75.72 %). Entrenar la cabeza separa notablemente ambas curvas: empuja los pares distintos hacia 0 y los de la misma persona hacia valores más altos, reduciendo el FNMR a la mitad (= 53–54 %) y casi duplicando la precisión de identificación (Rango-1 pasa de 20 % a 34 %).
- b)Ambas consiguen un rendimiento muy similar:
    Triplet separa mejor el umbral de verificación: aleja más la media de misma persona y logra un menor FNMR (52.6 %).
    ArcFace concentra a los distintos casi en cero y logra un mejor Rango-1 (34.6 %) en identificación.
- c) 
    - Triplet (fracción activa): Empieza muy alta al principio porque la red comete muchos errores y casi todas las ternas violan el margen alfa. Conforme aprende, la fracción activa desciende progresivamente al haber cada vez menos ternas que incumplan la condición.
    - ArcFace: Comienza con ángulos altos (= 70°–80°). El margen angular fuerza a la red a acercar las fotos a su representante, haciendo que el ángulo medio disminuya de forma constante y continua a lo largo de las épocas.

## P6. Hiperparámetros (validación)

**P6.** Completa la tabla de validación con las seis ejecuciones.

- **a)** ¿Qué efecto tiene α en triplet?
- **b)** ¿Qué ocurre en ArcFace con m = 0 frente a m > 0?
- **c)** Cada configuración se elige por su FNMR de validación a FMR = 1 %. ¿Por qué ese criterio y no, por ejemplo, la pérdida de entrenamiento más baja?
- **d)** ¿Qué configuración ha quedado elegida para cada pérdida?

| Ejecución | α (triplet) / m (ArcFace) | Época elegida | FNMR a FMR = 1 % | Rango-1 |
|---|---:|---:|---:|---:|
| Triplet | 0.1 |36 |0.5646 |0.2951 |
| Triplet | 0.2 | 22| 0.5263|0.337 |
| Triplet | 0.4 | 23| 0.5287|0.3424 |
| ArcFace | 0 | 21| 0.5532| 0.3297|
| ArcFace | 0.2 | 24| 0.5467| 0.3242|
| ArcFace | 0.5 | 23| 0.5455| 0.3461|

*Respuesta:*
- a) 
α marca la distancia mínima exigida entre positivos y negativos. Con 𝛼 = 0.1
α=0.1 el margen es demasiado permisivo y la red apenas se esfuerza en separar las identidades (peor FNMR y Rango-1). Al subirlo a 𝛼=0.2 ó 0.4, la red se ve forzada a generar agrupaciones más estrictas, reduciendo significativamente el error de verificación (FNMR baja de 56.5 % a 52.6 %).
- b)
Con 𝑚=0 (softmax estándar sin margen), la red solo busca acertar la clase sin obligar a que las fotos queden compactas, obteniendo peor rendimiento (FNMR = 55.3 %). Al meter un margen angular (𝑚=0.5), se fuerza a comprimir fuertemente las caras alrededor de su representante, mejorando tanto la verificación (FNMR baja a 54.5 %) como la identificación (Rango-1 sube al 34.6 %).
- c)
Porque la pérdida de train solo mide memorización y no permite comparar modelos entre sí. El FNMR a FMR = 1 % en validación evalúa la tarea real (tasa de falsos rechazos tolerando solo un 1 % de impostores) sobre identidades no vistas.

## P7. Test final

**P7.** Completa la tabla de test.

- **a)** Compara el FMR real en test con el 1 % objetivo y explica la diferencia.
- **b)** Incluye las curvas DET y CMC de test y comenta al menos una de las dos.

| Modelo | τ (de val) | FMR real | FNMR | Rango-1 |
|---|---:|---:|---:|---:|
| Extractor | 0.4738 | 0.0077 | 0.7467 | 0.1925 |
| Triplet | 0.6896 | 0.0096 | 0.5164 | 0.2676 |
| ArcFace | 0.3385 | 0.0103 | 0.5348 | 0.2958 |

*Respuesta:*
- **a)** En Triplet (0.96 %) y ArcFace (1.03 %), el FMR real en test se mantiene muy cercano al 1 % objetivo fijado en validación. La ligera diferencia se debe al cambio de distribución de datos: el umbral $\tau$ se calibró sobre las identidades y pares de validación, por lo que al evaluar identidades no vistas en test, la distribución de scores de impostores difiere ligeramente.
- **b)** 

![Curva DET test](results/eval_test/det.png)
![Curva CMC test](results/eval_test/cmc.png)

En la curva DET triplet es el mejor modelo del experimento, situándose su curva por debajo de la de ArcFace y logrando el menor FNMR para casi cualquier FMR. En la curva CMC ambos modelos superan al extractor, destacando ArcFace en Rango-1 estricto, aunque triplet lo supera conforme aumenta el rango.

## P8. Aciertos y fallos

**P8.** Elige **dos aciertos y dos fallos** con `per_probe.csv` e incluye su recuperación top-5.

- **a)** Explica causas plausibles de los fallos: pose, luz, gafas, edad, mal recorte, etc.
- **b)** ¿Fallan los dos modelos en los mismos casos?

| Probe (ID) | Acierto/fallo | Rango triplet | Rango ArcFace | Causa plausible |
|---|---|---:|---:|---|
|Alexandra_Stevenson_0001 | Acierto| 1| 1| Probablemente por tono de piel|
| Albrecht_Mentz_0002| Acierto|1 |1 | Gafas características|
| Al_Pacino_0003| Fallo| 39| 47|No identifica bien los rasgos faciales, el top 5 son personas muy diferentes entre sí |
| Arnold_Schwarzenegger_0010| Fallo (1/2)| 1| 66| No identifica bien los rasgos faciales, el top 5 son personas muy diferentes entre sí|

*Respuesta:*
- b) No siempre, en el caso de Arnold triplet acertó de lleno mientras que arcface se equivocó catastróficamente. En el otro caso ambos le dieron un rango similar.

## P9. Conclusión

**P9.** Conclusión.

- **a)** ¿Qué cambia al usar triplet o ArcFace?
- **b)** ¿Qué **no** puedes concluir con estos datos?

*Respuesta:*

- **a)**
Triplet compara fotos de tres en tres (ancla, positivo y negativo) y logra mejor verificación 1:1 (menor FNMR), mientras que ArcFace clasifica cada foto contra el representante de su clase con margen angular, compactando más los rasgos y dando mejor identificación (Rango-1).
- **b)**
No se puede concluir qué método es mejor en general: solo hemos entrenado una capa lineal con pocas personas (~400) y la red base congelada. Con millones de caras y entrenando la red completa, el comportamiento puede cambiar radicalmente.

## Fuentes
