"""Cinco tareas de ActionPrint. Contratos comunes a profesor y alumnado."""
import numpy as np


def mascara_movimiento(frames, umbral=15):
    """T1. uint8 [T,H,W], T>=2 -> bool [T-1,H,W]. Diferencia absoluta > umbral.

    Los frames ya están en gris y suavizados. Convertir antes de restar para
    evitar overflow uint8. Umbral expresado en intensidad [0,255].
    """
    # TODO T1
    frames = np.asarray(frames, dtype=np.float32)
    return np.abs(frames[1:] - frames[:-1]) > umbral



def construir_mei(mascaras):
    """T2. bool [N,H,W], N>=1 -> float32 [H,W] en {0,1}.

    Un píxel vale 1 si estuvo activo al menos una vez durante el clip completo.
    """
    return np.any(mascaras, axis=0).astype(np.float32)



def construir_mhi(mascaras, tau):
    """T3. bool [N,H,W], tau>=1 entero -> float32 [H,W] en [0,1].

    Inicializar H=0. Por cada máscara: activo -> tau; inactivo -> max(H-1,0).
    Devolver el estado FINAL dividido por tau. No sumar las máscaras.
    tau cuenta transiciones muestreadas, no segundos ni frames originales.
    """
    # TODO T3
    H = np.zeros(mascaras.shape[1:], dtype=np.float32)
    for mask in mascaras:
        H = np.maximum(H - 1.0, 0.0)
        H[mask] = tau
    return (H / np.float32(tau)).astype(np.float32)

def representar(frames, tipo, umbral, tau, descriptor):
    """T4. Conectar T1-T3 con descriptor(plantilla, soporte).

    tipo: 'MEI' o 'MHI'. soporte: MEI>0, idéntico para ambas representaciones.
    Devolver (vector float32 [1024], plantilla float32 [H,W]).
    El descriptor proporcionado resuelve recorte, resize y normalización.
    """
    # TODO T4
    mascaras = mascara_movimiento(frames, umbral)
    mei = construir_mei(mascaras)
    soporte = mei > 0
    if tipo == 'MEI':
        plantilla = mei
    elif tipo == 'MHI':
        plantilla = construir_mhi(mascaras, tau)
    else:
        raise ValueError(f'Tipo no soportado: {tipo}')
    return descriptor(plantilla, soporte), plantilla


def evaluar(y_real, y_pred, n_clases):
    """T5. Etiquetas enteras [0,n_clases). Devuelve dict serializable a JSON.

    confusion: lista de listas, filas reales, columnas predichas.
    accuracy: aciertos/total. recall_por_clase: TP/soporte de cada fila.
    balanced_accuracy: media de recalls de clases presentes.
    Clase sin soporte: recall None. Entrada vacía: accuracy y balanced None.
    """
    # TODO T5
    cm = [[0] * n_clases for _ in range(n_clases)]
    for r, p in zip(y_real, y_pred):
        cm[int(r)][int(p)] += 1
    total = sum(sum(fila) for fila in cm)
    aciertos = sum(cm[i][i] for i in range(n_clases))
    accuracy = aciertos / total if total > 0 else None
    recall_por_clase = [
        cm[i][i] / sum(cm[i]) if sum(cm[i]) > 0 else None
        for i in range(n_clases)
    ]
    presentes = [r for r in recall_por_clase if r is not None]
    balanced_accuracy = sum(presentes) / len(presentes) if presentes else None
    return {
        'confusion': cm,
        'accuracy': accuracy,
        'recall_por_clase': recall_por_clase,
        'balanced_accuracy': balanced_accuracy,
    }
