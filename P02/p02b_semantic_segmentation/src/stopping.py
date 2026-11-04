"""T7: Criterio determinista de parada temprana por estancamiento de la pérdida."""


def should_stop(history, settings):
    """Contrato: history=list de épocas completas (epoch, train, val, seconds).
    settings=dict JSON de stopping.json, con description no vacía.
    Devuelve (bool, str): continuar -> (False, ""); parar -> (True, motivo no vacío).
    Función pura: no modifica argumentos, no usa test, azar, modelo ni reloj.
    Debe ser determinista, independiente de la arquitectura y usar solo el historial
    train/val. Mismo código y settings para ambos modelos; épocas finales pueden diferir.
    Los parámetros adicionales los define/documenta el alumno. Vacío -> continuar.
    """
    if not history:
        return False, ""

    patience = settings.get("patience", 5)
    min_delta = settings.get("min_delta", 1e-5)
    monitor = settings.get("monitor", "val")
    min_epochs = settings.get("min_epochs", patience)

    if len(history) < min_epochs:
        return False, ""

    best_loss = float("inf")
    epochs_without_improvement = 0

    for entry in history:
        current_loss = entry[monitor]["loss"]
        if current_loss < best_loss - min_delta:
            best_loss = current_loss
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

    if epochs_without_improvement >= patience:
        reason = (
            f"Parada temprana: la pérdida de {monitor} no disminuyó al menos {min_delta} "
            f"durante {epochs_without_improvement} épocas consecutivas (mejor: {best_loss:.6f})."
        )
        return True, reason

    return False, ""
