# ActionPrint · Informe

**Autoría:** Ildefonso Ramos Millón · **Fecha:** 26/11/2026 · **Entorno:** Local

Máximo dos páginas equivalentes. Sustituye las indicaciones por tus resultados; no copies el enunciado. Declara las fuentes y ayudas utilizadas.

Asistido por Gemini.

## Comparación final

Indica número de vídeos train/val/test y confirma que las personas no se mezclan. Protocolo: 32 frames, umbral 15, tau 31, descriptor 32×32 L2, SVM RBF C=10 y gamma=scale.

Se utilizan 74 vídeos en total repartidos en 40 de train, 18 de val y 16 de test. Las personas no se mezclan entre particiones: train contiene a daria, denis, eli, ido e ira; val contiene a lena y lyova; y test contiene a moshe y shahar.

| Representación | Accuracy test | Balanced accuracy test |
|---|---:|---:|
| MEI | 0.8125 | 0.8125 |
| MHI | 0.875 | 0.875 |

Explica qué representación funciona mejor en este experimento y una limitación de la comparación. No generalices a cualquier acción o cámara.

En este experimento funciona mejor MHI (0.875 frente a 0.8125 en test), porque al conservar qué zonas se movieron más recientemente distingue mejor acciones con desplazamiento horizontal como walk, mientras que MEI colapsa todo el recorrido en una franja uniforme y falla en los dos clips de walk del test. Una limitación importante de la comparación es que el conjunto de test es muy pequeño (16 vídeos de solo 2 personas, con 2 ejemplos por clase, por lo que un único acierto o fallo varía mucho la métrica), además de que todos los clips están grabados con cámara fija y fondo estático.

## Orden temporal

Inserta la figura de inversión sobre un clip de validación e indica su ID. ¿Por qué MEI no cambia? ¿Qué cambia en MHI? ¿Permite reconstruir el orden completo de la acción?

![Inversión temporal en lena_wave2](resultados/analisis/inversion.png)

El clip de validación analizado es lena_wave2 (con mei_igual: true y mhi_diferencia_media: 0.0097). MEI no cambia porque solo registra en qué píxeles hubo movimiento en algún momento del clip, sin tener en cuenta el orden en que ocurrieron las activaciones. En cambio, MHI sí cambia porque las zonas activas al final del clip original pasan al principio del invertido (quedan más oscuras al decaer) y las del principio pasan al final (quedan más brillantes). Aun así, MHI no permite reconstruir el orden completo de la acción, ya que cada vez que un píxel vuelve a activarse su valor se reinicia a tau y sobrescribe las activaciones anteriores, además de olvidarse cualquier actividad anterior a tau transiciones.

## Errores y límites

Identifica dos errores en `predicciones.csv`: ID, representación, clase real y predicha. Examina sus huellas y propone una causa plausible. Si no hay dos errores, declara la circunstancia y completa con aciertos difíciles.

El primer ejemplo es moshe_walk con la representación MEI, donde la clase real es walk y la predicción es jump. En la imagen se observa que la huella MEI forma una franja horizontal ancha y completamente blanca a lo largo de casi todo el encuadre, mientras que en MHI (que sí acierta walk) se distingue el gradiente temporal de izquierda a derecha. Una hipótesis plausible es que, al colapsar todo el recorrido en un bloque binario uniforme sin información temporal y redimensionarlo a 32x32, la huella queda muy parecida a la de saltar avanzando (jump), lo que confunde al clasificador.

El segundo ejemplo es moshe_wave1, donde tanto MEI como MHI predicen bend en lugar de wave1. Se observa que el cuerpo permanece quieto y solo se marca el brazo izquierdo formando un abanico lateral en la parte superior junto con un trazo fino debajo. Como el resto del cuerpo estático no aparece en la huella, la hipótesis es que al recortar al soporte y centrar en 32x32, esa silueta asimétrica hacia un lado se asemeja a la de inclinarse (bend), haciendo que fallen ambos modelos.

¿Qué ocurriría con movimiento de cámara? ¿Qué información temporal elimina el muestreo uniforme a 32 frames? Distingue observaciones de hipótesis.

Si se mueve la cámara, al restar fotogramas consecutivos sin compensar el movimiento global, el fondo entero cambia de intensidad y se marca como activo, contaminando tanto la MEI como la MHI y estropeando el recorte del sujeto. Por otro lado, al normalizar la duración a 32 frames se pierde la duración real y la velocidad física de la acción (acciones rápidas y lentas quedan muestreadas igual para tau), además de que en vídeos largos se pueden perder movimientos rápidos entre muestras.
