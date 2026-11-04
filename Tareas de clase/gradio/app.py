import cv2
import gradio as gr
import numpy as np


def procesar(imagen, tam_kernel, umbral_bajo, umbral_alto):
    if imagen is None:
        raise gr.Error("Primero introduce una imagen.")
    
    k = int(tam_kernel)
    bajo = int(umbral_bajo)
    alto = int(umbral_alto)
    if k < 1 or k % 2 == 0:
        raise gr.Error("El tamaño del kernel debe ser positivo e impar.")
    if bajo >= alto:
        raise gr.Error("El umbral inferior debe ser menor que el superior.")
    gris = cv2.cvtColor(src=imagen, code=cv2.COLOR_RGB2GRAY)
    suavizada = cv2.GaussianBlur(
        src=gris, ksize=(k, k), sigmaX=0
    )
    bordes = cv2.Canny(
        image=suavizada, threshold1=bajo, threshold2=alto
    )
    
    elemento = np.ones(shape=(3,3), dtype=np.uint8)
    dilatada = cv2.dilate(
        src=bordes, kernel=elemento, iterations=1      
    )
    etapas = [
        (imagen, "Original RGB"),
        (gris, "Escala de grises"),
        (suavizada, "Suavizado gaussiano"),
        (bordes, "Bordes Canny"),
        (dilatada, "Bordes dilatados")
    ]
    return bordes, etapas

with gr.Blocks() as demo:
    gr.Markdown("# Explorador de bordes con OpenCV")
    with gr.Row():
        entrada = gr.Image(
            label="Imagen de entrada",
            sources=["upload", "webcam", "clipboard"],
            type="numpy",
            image_mode="RGB",
        )
        salida = gr.Image(
            label="Resultado",
            interactive=False,
            format="png",
        )
        
    with gr.Row():
        kernel = gr.Slider(
            minimum=1, maximum=15, value=5, step=2,
            precision=0, label="Tamaño del kernel gaussiano",
        )
        inferior = gr.Slider(
            minimum=0, maximum=255, value=50, step=1,
            precision=0, label="Umbral inferior",
        )
        superior = gr.Slider(
            minimum=0, maximum=255, value=150, step=1,
            precision=0, label="Umbral superior",
        )
        
    boton = gr.Button("Procesar")
    
    galeria = gr.Gallery(
        label="Etapas del procesamiento",
        columns=2,
        interactive=False,
        format="png",
    )
    
    boton.click(
        fn=procesar,
        inputs=[entrada, kernel, inferior, superior],
        outputs=[salida, galeria],
    )

if __name__ == "__main__":
    demo.launch()
