from ultralytics import YOLO


def main():
    """
    Script 1: detección de objetos con YOLOv8 usando la cámara web.
    Equivale al apartado (3 puntos) 1 Script de iniciación.
    """
    # El modelo descargará automáticamente los pesos 'yolov8n.pt' la primera vez
    pesos_yolo = "yolov8n.pt"

    # Instancia del modelo YOLO con los pesos especificados
    model = YOLO(pesos_yolo)

    try:
        # Realiza la detección de objetos en el flujo de vídeo de la cámara del computador
        # source=0 -> cámara web por defecto
        # show=True -> muestra una ventana con los resultados
        # save=True -> guarda los frames procesados en la carpeta 'runs/detect'
        results = model(
            source=0,
            show=True,
            conf=0.3,
            save=True,
        )
        print("Detección finalizada. Resultados guardados en la carpeta 'runs/detect'.")
        return results
    except Exception as e:
        print("Ocurrió un error al realizar la detección de objetos:", e)


if __name__ == "__main__":
    main()

