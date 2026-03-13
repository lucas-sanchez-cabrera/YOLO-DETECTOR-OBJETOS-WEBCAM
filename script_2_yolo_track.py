"""
Script 2: tracking con YOLOv8.

Parte 2 de la tarea:
- Script base de tracking: model.track(source="0", conf=0.3, iou=0.5, show=True)
- 2.1 Modificar el script para rastrear otro objeto de la lista COCO.

En este ejemplo se rastrea la clase 'car' (coche) en lugar de 'person'.
Puedes cambiar la variable TARGET_CLASS_NAME por cualquier clase de COCO.
"""

from ultralytics import YOLO

# Clase objetivo de COCO para rastrear (ejemplos: "person", "car", "bicycle", "dog", ...)
TARGET_CLASS_NAME = "person"


def main():
    # Carga del modelo YOLOv8 pequeño entrenado en COCO
    model = YOLO("yolov8n.pt")

    # Obtenemos el diccionario de nombres de clases (id -> nombre)
    names = model.names

    # Buscamos el id de la clase objetivo
    class_id = None
    for cid, cname in names.items():
        if cname == TARGET_CLASS_NAME:
            class_id = cid
            break

    if class_id is None:
        print(
            f"No se encontró la clase '{TARGET_CLASS_NAME}' en el modelo COCO. "
            f"Clases disponibles: {list(names.values())}"
        )
        return

    print(f"Rastreando la clase '{TARGET_CLASS_NAME}' (id={class_id})")

    # Ejecutamos el tracking SOLO para la clase indicada usando el parámetro 'classes'
    # source=0 -> cámara web
    # show=True -> muestra ventana con el vídeo y el tracking
    # classes=[class_id] -> solo rastrea la clase seleccionada
    results = model.track(
        source=0,
        conf=0.3,
        iou=0.5,
        show=True,
        classes=[class_id],
    )

    return results


if __name__ == "__main__":
    main()

