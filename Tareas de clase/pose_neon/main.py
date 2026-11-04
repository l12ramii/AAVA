"""Extremidades de neón.

Un único fichero de código; no necesita imágenes ni módulos locales adicionales.
Python recomendado: 3.11 o 3.12. En un entorno limpio:
    python -m pip install mediapipe gradio opencv-contrib-python numpy
    python app.py
Abre la dirección local que aparece en la terminal. Detén con Ctrl+C.
La primera inferencia descarga el modelo Lite oficial junto a este archivo.
Lo primero: instala dependencias y procesa una foto para dejarlo descargado.
Después puede funcionar sin Internet. No se entrenan modelos ni se usa webcam.

Completa los cuatro bloques To Do y elimina sus NotImplementedError.
El resto de la aplicación está resuelto. Hasta completarlos, la interfaz
se abre, pero el procesamiento muestra el primer bloque pendiente.

Prueba una foto de cuerpo entero, bien iluminada, con una sola persona.

Documentación:
https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/python
https://www.gradio.app/docs/gradio/blocks
https://docs.opencv.org/4.x/d4/d13/tutorial_py_filtering.html
"""

import math
from pathlib import Path
from threading import Lock
from urllib.request import urlopen

import cv2
import numpy as np

MODEL_PATH = Path(__file__).resolve().with_name("pose_landmarker_lite.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)

# Índices MediaPipe: izquierda/derecha anatómicas de la persona.
# Hombros 11/12, codos 13/14, muñecas 15/16,
# caderas 23/24, rodillas 25/26, tobillos 27/28.
BRAZOS = ((11, 13), (13, 15), (12, 14), (14, 16))
PIERNAS = ((23, 25), (25, 27), (24, 26), (26, 28))
COLORES = {
    "Cian": (0, 255, 255),
    "Magenta": (255, 0, 255),
    "Verde": (80, 255, 50),
    "Naranja": (255, 130, 0),
}
# Todo el flujo es RGB: Gradio -> MediaPipe -> OpenCV -> Gradio.
# OpenCV dibuja los valores dados en los canales; aquí NO convertimos a BGR.
_detector = None
_lock = Lock()


def detectar_pose(imagen):
    """Modelo persistente en CPU y modo IMAGE; acceso serializado."""
    import mediapipe as mp

    global _detector
    with _lock:
        if _detector is None:
            if not MODEL_PATH.is_file():
                temporal = MODEL_PATH.with_suffix(".download")
                try:
                    print("Descargando MediaPipe Pose Landmarker Lite...")
                    with urlopen(MODEL_URL, timeout=60) as respuesta:
                        datos = respuesta.read()
                    if not datos:
                        raise OSError("El servidor devolvió un archivo vacío.")
                    temporal.write_bytes(datos)
                    temporal.replace(MODEL_PATH)
                except Exception as exc:
                    temporal.unlink(missing_ok=True)
                    raise RuntimeError(
                        "No se pudo descargar el modelo. Comprueba Internet y "
                        "los permisos de la carpeta, o descarga manualmente "
                        f"{MODEL_URL} y guárdalo en {MODEL_PATH}."
                    ) from exc
            opciones = mp.tasks.vision.PoseLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(
                    # El buffer evita problemas con rutas Unicode en Windows.
                    model_asset_buffer=MODEL_PATH.read_bytes(),
                    delegate=mp.tasks.BaseOptions.Delegate.CPU,
                ),
                running_mode=mp.tasks.vision.RunningMode.IMAGE,
                num_poses=1,
                min_pose_detection_confidence=0.5,
                min_pose_presence_confidence=0.5,
            )
            _detector = mp.tasks.vision.PoseLandmarker.create_from_options(opciones)
        entrada = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(imagen),
        )
        resultado = _detector.detect(entrada)
    return resultado.pose_landmarks


def punto_en_pixeles(punto, ancho, alto):
    """Devuelve (x, y) en píxeles, o None si queda fuera del encuadre."""
    if not (math.isfinite(punto.x) and math.isfinite(punto.y)):
        return None
    if not (0 <= punto.x <= 1 and 0 <= punto.y <= 1):
        return None
    # To Do 1 (3 min): convertir coordenadas normalizadas a píxeles.
    # Define x e y como enteros; x depende de ancho, y de alto.
    # Limita x a ancho-1 e y a alto-1 (el valor normalizado puede ser 1).
    x = min(int(punto.x * ancho), ancho - 1)
    y = min(int(punto.y * alto), alto - 1)
    # Origen de imagen: arriba a la izquierda; y crece hacia abajo.
    return x, y


def dibujar_extremidades(imagen, puntos, conexiones, color, grosor, umbral):
    """Capa de neón y núcleo blanco; se omiten extremos poco fiables."""
    capa = np.zeros_like(imagen)
    nucleo = np.zeros_like(imagen)
    alto, ancho = imagen.shape[:2]
    dibujados = 0
    for i, j in conexiones:
        a, b = puntos[i], puntos[j]
        if min(a.visibility, b.visibility, a.presence, b.presence) < umbral:
            continue
        inicio = punto_en_pixeles(a, ancho, alto)
        fin = punto_en_pixeles(b, ancho, alto)
        if inicio is None or fin is None:
            continue
        # To Do 2 (5 min): dibujar el limb en ambas capas.
        cv2.line(capa, inicio, fin, color, grosor, cv2.LINE_AA)
        cv2.line(nucleo, inicio, fin, (255, 255, 255), max(1, grosor // 3), cv2.LINE_AA)
        # En capa: usa color y grosor. En nucleo: blanco (255,255,255)
        # y grosor max(1, grosor//3). cv2.line modifica el destino.
        dibujados += 1
    return capa, nucleo, dibujados


def componer_neon(imagen, capa, nucleo, radio, intensidad, fondo):
    """Fondo atenuado + halo coloreado + tubo coloreado + núcleo blanco."""
    # To Do 3 (2 min): genera halo desenfocando capa.
    # Usa cv2.GaussianBlur con tamaño (0,0) para que OpenCV calcule
    # el kernel, y sigmaX y sigmaY iguales a radio.
    halo = cv2.GaussianBlur(capa, (0, 0), sigmaX=radio, sigmaY=radio)
    # To Do 4 (3 min): define resultado como la suma de cuatro términos:
    # imagen*fondo + halo*intensidad + capa*0.8 + nucleo*0.9.
    # Convierte CADA imagen/capa a np.float32 ANTES de operar.
    imagen_f = imagen.astype(np.float32)
    halo_f = halo.astype(np.float32)
    capa_f = capa.astype(np.float32)
    nucleo_f = nucleo.astype(np.float32)
    resultado = imagen_f * fondo + halo_f * intensidad + capa_f * 0.8 + nucleo_f * 0.9
    # La línea de retorno ya limita los valores y recupera uint8.
    return np.clip(resultado, 0, 255).astype(np.uint8), halo


def procesar(imagen, zona, color, grosor, radio, intensidad, fondo, umbral):
    import gradio as gr

    if imagen is None:
        raise gr.Error("Sube una fotografía antes de aplicar el efecto.")
    # Limitar el tamaño evita imágenes enormes y facilita la práctica en CPU.
    h, w = imagen.shape[:2]
    escala = min(1.0, 1280 / max(h, w))
    if escala < 1:
        imagen = cv2.resize(
            imagen, (round(w * escala), round(h * escala)), interpolation=cv2.INTER_AREA
        )
    imagen = np.ascontiguousarray(imagen, dtype=np.uint8)
    try:
        poses = detectar_pose(imagen)
    except Exception as exc:
        raise gr.Error(f"No se pudo estimar la pose: {exc}") from exc
    if not poses:
        return (
            imagen,
            np.zeros_like(imagen),
            "No se detectó una persona. Prueba otra foto con el cuerpo visible.",
        )
    conexiones = {
        "Brazos": BRAZOS,
        "Piernas": PIERNAS,
        "Brazos y piernas": BRAZOS + PIERNAS,
    }[zona]
    try:
        capa, nucleo, n = dibujar_extremidades(
            imagen, poses[0], conexiones, COLORES[color], int(grosor), umbral
        )
        salida, halo = componer_neon(imagen, capa, nucleo, radio, intensidad, fondo)
    except NotImplementedError as exc:
        raise gr.Error(str(exc)) from exc
    mensaje = f"Una pose detectada · {n}/{len(conexiones)} segmentos dibujados."
    if n == 0:
        mensaje += " Prueba otra foto o reduce el umbral de visibilidad."
    return salida, halo, mensaje


def crear_app():
    import gradio as gr

    with gr.Blocks(title="Extremidades de neón", analytics_enabled=False) as demo:
        gr.Markdown(
            "# Extremidades de neón\n"
            "Sube una fotografía con una persona y transforma sus extremidades "
            "en tubos de luz. Ajusta los controles y pulsa **Aplicar efecto**."
        )
        with gr.Row():
            entrada = gr.Image(
                label="Fotografía",
                sources=["upload", "clipboard"],
                type="numpy",
                image_mode="RGB",
            )
            salida = gr.Image(label="Resultado", type="numpy", interactive=False)
        with gr.Row():
            zona = gr.Dropdown(
                ["Brazos", "Piernas", "Brazos y piernas"],
                value="Brazos y piernas",
                label="Extremidades",
            )
            color = gr.Dropdown(list(COLORES), value="Cian", label="Color")
        with gr.Row():
            grosor = gr.Slider(2, 24, value=8, step=1, label="Grosor (píxeles)")
            radio = gr.Slider(
                1, 30, value=10, step=1, label="Extensión del halo (sigma)"
            )
            intensidad = gr.Slider(
                0, 10, value=4, step=0.1, label="Intensidad del halo"
            )
        with gr.Row():
            fondo = gr.Slider(
                0, 1, value=0.6, step=0.05, label="Brillo de la fotografía"
            )
            umbral = gr.Slider(
                0, 1, value=0.5, step=0.05, label="Umbral de visibilidad/presencia"
            )
        boton = gr.Button("Aplicar efecto", variant="primary")
        estado = gr.Textbox(label="Estado", interactive=False)
        with gr.Accordion("Ver el halo por separado", open=False):
            vista_halo = gr.Image(
                label="Halo coloreado", type="numpy", interactive=False
            )
        gr.Markdown(
            "**Para explorar:** compara un halo estrecho y otro ancho. "
            "¿Qué sucede al bajar el umbral con una extremidad oculta? "
            "Los controles de grosor y halo usan píxeles de la imagen procesada "
            "(lado máximo: 1280 px)."
        )
        boton.click(
            procesar,
            inputs=[entrada, zona, color, grosor, radio, intensidad, fondo, umbral],
            outputs=[salida, vista_halo, estado],
            concurrency_limit=1,
        )
    return demo


if __name__ == "__main__":
    crear_app().launch(server_name="127.0.0.1", share=False)
