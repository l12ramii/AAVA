# Portada (una página separada)

**FaceMatch · AAVA · Curso 2026–2027**  
Nombre, grupo, fecha, autoría y ayuda recibida (personas, herramientas, fuentes).

> Entrega `memoria/INFORME.md` y el PDF derivado `memoria/INFORME.pdf`, con el mismo contenido. Máximo cuatro páginas más portada. Tablas y figuras cuentan dentro de las cuatro páginas.
>
> Este informe responde **P5–P9**. P1–P4 se responden en el notebook.
>
> Las tablas salen de los `comparison.csv` y de la tabla de ejecuciones que muestra el notebook. Las figuras están en `results/`: copia a `memoria/` las que uses y enlázalas con rutas relativas, por ejemplo `![histogramas](histograms_val.png)`. No incluyas fotos tuyas ni de terceros.

## Datos

| Partición | Personas | Fotos | Pares misma persona | Pares personas distintas |
|---|---:|---:|---:|---:|
| Train | | | — | — |
| Val | | | | |
| Test | | | | |

Los pares de val y test están en las columnas `pares_misma` y `pares_distintas` de `comparison.csv`. Las personas y fotos de cada partición las imprime `prepare_data.py`.

## P5. Comparación principal en validación

**P5.** Completa la tabla de validación.

- **a)** Con los histogramas de scores (misma persona / personas distintas): ¿qué aporta entrenar la cabeza frente al baseline `extractor`?
- **b)** ¿Qué pérdida separa mejor las dos distribuciones?
- **c)** Comenta las curvas de entrenamiento: la fracción activa en triplet y el ángulo medio a W_c en ArcFace.

| Modelo | Época elegida | τ | FNMR a FMR = 1 % | Rango-1 |
|---|---:|---:|---:|---:|
| Extractor (sin entrenar) | — | | | |
| Triplet (α = 0.2) | | | | |
| ArcFace (s = 16, m = 0.5) | | | | |

*Respuesta:*

## P6. Hiperparámetros (validación)

**P6.** Completa la tabla de validación con las seis ejecuciones.

- **a)** ¿Qué efecto tiene α en triplet?
- **b)** ¿Qué ocurre en ArcFace con m = 0 frente a m > 0?
- **c)** Cada configuración se elige por su FNMR de validación a FMR = 1 %. ¿Por qué ese criterio y no, por ejemplo, la pérdida de entrenamiento más baja?
- **d)** ¿Qué configuración ha quedado elegida para cada pérdida?

| Ejecución | α (triplet) / m (ArcFace) | Época elegida | FNMR a FMR = 1 % | Rango-1 |
|---|---:|---:|---:|---:|
| Triplet | 0.1 | | | |
| Triplet | 0.2 | | | |
| Triplet | 0.4 | | | |
| ArcFace | 0 | | | |
| ArcFace | 0.2 | | | |
| ArcFace | 0.5 | | | |

*Respuesta:*

## P7. Test final

**P7.** Completa la tabla de test.

- **a)** Compara el FMR real en test con el 1 % objetivo y explica la diferencia.
- **b)** Incluye las curvas DET y CMC de test y comenta al menos una de las dos.

| Modelo | τ (de val) | FMR real | FNMR | Rango-1 |
|---|---:|---:|---:|---:|
| Extractor | | | | |
| Triplet | | | | |
| ArcFace | | | | |

*Respuesta:*

## P8. Aciertos y fallos

**P8.** Elige **dos aciertos y dos fallos** con `per_probe.csv` e incluye su recuperación top-5.

- **a)** Explica causas plausibles de los fallos: pose, luz, gafas, edad, mal recorte, etc.
- **b)** ¿Fallan los dos modelos en los mismos casos?

| Probe (ID) | Acierto/fallo | Rango triplet | Rango ArcFace | Causa plausible |
|---|---|---:|---:|---|
| | | | | |
| | | | | |
| | | | | |
| | | | | |

*Respuesta:*

## P9. Conclusión

**P9.** Conclusión.

- **a)** ¿Qué cambia al usar triplet o ArcFace?
- **b)** ¿Qué **no** puedes concluir con estos datos?

*Respuesta:*

## Fuentes
