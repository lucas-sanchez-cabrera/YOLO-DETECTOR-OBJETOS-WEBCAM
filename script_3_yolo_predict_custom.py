"""
Script 3: Predicción con modelo YOLO entrenado (TAREA 6 - apartados 3.6 y 3.7).

Según el PDF "TAREA 6 DETECCIÓN DE OBJETOS CON YOLO":
- 3.6 Predicción: cargar modelo, predecir en la cámara, dibujar bounding boxes.
- 3.7 Mostrar TODOS los bounding box y sus etiquetas (clase + confianza).

Puedes elegir:
- USAR_MI_MODELO_ENTRENADO = True  → usa best.pt o last_custom.pt (tu modelo)
- USAR_MI_MODELO_ENTRENADO = False → usa yolov8n.pt (COCO: personas, móviles, etc.)
Pulsa 'q' o ESC para salir.
"""

import cv2
from ultralytics import YOLO
from pathlib import Path

# === CONFIGURACIÓN ===
BASE_DIR = Path(__file__).resolve().parent
# True = usar tu modelo entrenado (best.pt o last_custom.pt). False = COCO (yolov8n.pt).
USAR_MI_MODELO_ENTRENADO = True
# Con modelo entrenado suele hacer falta bajar más la confianza para que marque en cámara.
CONF_COCO = 0.25
CONF_ENTRENADO = 0.15  # Si no marca nada, prueba 0.10 o 0.05
CAMARA_ID = 0


def elegir_modelo():
    """Devuelve (ruta, tipo, conf). Con modelo entrenado usa conf más bajo para que marque en cámara."""
    if USAR_MI_MODELO_ENTRENADO:
        for nombre in ("best.pt", "last_custom.pt"):
            for ruta in (BASE_DIR / nombre, BASE_DIR / "modelos" / nombre):
                if ruta.is_file():
                    return str(ruta), "tu modelo entrenado", CONF_ENTRENADO
        print("No se encontró best.pt ni last_custom.pt. Usando COCO (yolov8n.pt).")
    return "yolov8n.pt", "COCO (yolov8n)", CONF_COCO


def main():
    model_path, tipo, conf = elegir_modelo()
    print(f"Modelo: {model_path} ({tipo}), conf={conf}")
    model = YOLO(model_path)
    print(f"Clases que detecta: {list(model.names.values())}")

    cap = cv2.VideoCapture(CAMARA_ID)
    if not cap.isOpened():
        print("No se pudo abrir la cámara.")
        return

    print("Cámara activa. Pulsa 'q' o ESC para salir.")
    if tipo == "tu modelo entrenado" and conf == CONF_ENTRENADO:
        print("(Si no ves cajas, baja CONF_ENTRENADO a 0.10 o 0.05 en el script)")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("No se pudo leer el frame.")
            break

        # Predicción (3.6). conf más bajo con modelo entrenado para que marque en cámara
        results = model(frame, conf=conf, iou=0.5, verbose=False)
        if results:
            frame = results[0].plot()  # Imagen con bboxes y etiquetas (clase + confianza)

        cv2.imshow("YOLO - Cámara (q o ESC para salir)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
