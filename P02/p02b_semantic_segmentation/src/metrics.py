import torch
from .dataset import IGNORE_INDEX


class SegmentationMetrics:
    """Filas=real, columnas=predicho; se acumula el conjunto entero antes de dividir."""

    def __init__(self):
        self.confusion = torch.zeros((2, 2), dtype=torch.int64)

    def update(self, prediction, target):
        prediction, target = prediction.detach().cpu(), target.detach().cpu()
        if prediction.shape != target.shape:
            raise ValueError("Predicción y etiqueta deben tener la misma forma.")
        valid = target != IGNORE_INDEX
        p, t = prediction[valid].long(), target[valid].long()
        if ((p < 0) | (p > 1) | (t < 0) | (t > 1)).any():
            raise ValueError("Se esperan clases 0 y 1.")
        self.confusion += torch.bincount(2 * t + p, minlength=4).reshape(2, 2)

    def compute(self):
        """Una clase sin unión devuelve None y no participa en mIoU; sin válidos, todo None."""
        # TODO T4_METRICS: Calcula IoU fondo/mascota, miou y pixel_accuracy a partir de self.confusion; unión cero -> None.
        # compute() usa self.confusion (filas reales, columnas predichas)
        # y devuelve las claves iou_background, iou_pet, miou, pixel_accuracy como float o None.
        # Clase con unión cero: None y excluida de mIoU; sin válidos: todas None.
        # update resuelto excluye 255. Calcular desde la confusión global; no promediar IoU por lote.
        totalSum = torch.sum(self.confusion)
        if totalSum == 0:
            return {
                "iou_background": None,
                "iou_pet": None,
                "miou": None,
                "pixel_accuracy": None,
            }
        iou_background = 0
        iou_pet = 0
        iou_list = []
        miou = None
        pixel_accuracy = float(torch.diag(self.confusion).sum() / totalSum)

        intersectionBg = self.confusion[0][0]
        intersectionPet = self.confusion[1][1]

        unionBg = torch.sum(self.confusion[0]) + self.confusion[1][0]  
        unionPet = torch.sum(self.confusion[1]) + self.confusion[0][1] 

        if unionBg == 0:
            iou_background = None
        else:
            iou_background = float(intersectionBg/unionBg)
            iou_list.append(iou_background)
        if unionPet == 0:
            iou_pet = None
        else:
            iou_pet = float(intersectionPet/unionPet)
            iou_list.append(iou_pet)

        if iou_list:
            miou = float(sum(iou_list) / len(iou_list))

        return {
                "iou_background": iou_background,
                "iou_pet": iou_pet,
                "miou": miou,
                "pixel_accuracy": pixel_accuracy,
            }
