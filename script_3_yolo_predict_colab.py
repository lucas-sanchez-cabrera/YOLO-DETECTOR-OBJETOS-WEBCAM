"""
Script 3 - Predicción con modelo YOLOv8 entrenado (según PDF TAREA 6).

- En LOCAL: usa la CÁMARA (source=0), modelo best.pt, dibuja todos los bounding
  boxes y etiquetas (clase + confianza). Pulsa 'q' o ESC para salir.
- En COLAB: sube modelo e imagen; muestra y guarda la predicción.
"""

from pathlib import Path

# Detectar si estamos en Colab
try:
    from google.colab import files
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

import cv2
from ultralytics import YOLO

# Cámara: 0 = webcam por defecto
CAMARA_ID = 0
CONF_COCO = 0.2
# Con modelo entrenado hace falta bajar la confianza para que marque en cámara.
CONF_ENTRENADO = 0.15  # Si no marca nada, prueba 0.10 o 0.05
# True = usar tu modelo entrenado (best.pt o last_custom.pt). False = COCO (yolov8n.pt).
USAR_MI_MODELO_ENTRENADO = True


def buscar_modelo(base_dir: Path):
    """Devuelve (ruta_modelo, tipo). Prioriza tu modelo si USAR_MI_MODELO_ENTRENADO."""
    if USAR_MI_MODELO_ENTRENADO:
        for nombre in ("best.pt", "last_custom.pt"):
            for ruta in (base_dir / nombre, base_dir / "modelos" / nombre):
                if ruta.is_file():
                    return ruta, "tu modelo entrenado"
        for pt in (base_dir / "modelos").glob("*.pt"):
            return pt, "tu modelo entrenado"
        print("No se encontró best.pt ni last_custom.pt. Usando COCO (yolov8n.pt).")
    return None, "COCO (yolov8n)"


def resolver_ruta_modelo(base_dir: Path):
    """Ruta final del modelo y etiqueta para mostrar."""
    ruta, tipo = buscar_modelo(base_dir)
    if ruta is not None:
        return str(ruta), tipo
    return "yolov8n.pt", tipo


def dibujar_detecciones(frame, result, names_dict):
    """Dibuja todos los bounding boxes y etiquetas (clase + confianza)."""
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return frame
    for box in boxes:
        xyxy = box.xyxy[0]
        xmin, ymin, xmax, ymax = int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        class_name = names_dict.get(cls_id, f"id_{cls_id}")
        cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
        label = f"{class_name} {conf:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(
            frame,
            (xmin, ymin - th - baseline),
            (xmin + tw, ymin),
            (0, 255, 0),
            thickness=-1,
        )
        cv2.putText(
            frame, label, (xmin, ymin - baseline),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, lineType=cv2.LINE_AA,
        )
    return frame


def run_camara(model_path: str, es_entrenado: bool, iou=0.5):
    """Predicción en vivo con la cámara. Con modelo entrenado usa conf más bajo para que marque."""
    conf = CONF_ENTRENADO if es_entrenado else CONF_COCO
    model = YOLO(model_path)
    nombres = list(model.names.values()) if hasattr(model, "names") and model.names else []
    print(f"Modelo cargado. Clases que detecta ({len(nombres)}): {nombres}")
    print(f"Umbral de confianza: {conf}" + (" (modelo entrenado; si no marca, baja CONF_ENTRENADO)" if es_entrenado else ""))

    cap = cv2.VideoCapture(CAMARA_ID)
    if not cap.isOpened():
        print("No se pudo abrir la cámara.")
        return
    print("Cámara activa. Pulsa 'q' o ESC para salir.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("No se pudo leer el frame.")
            break
        results = model(frame, conf=conf, iou=iou, verbose=False)
        if results:
            frame = results[0].plot()  # Dibujo oficial de Ultralytics (clase + confianza)
        cv2.imshow("YOLO - Cámara (q o ESC para salir)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            break
    cap.release()
    cv2.destroyAllWindows()


def cargar_archivos_colab():
    """En Colab: subir modelo e imagen con el widget de archivos."""
    print("Sube el archivo del modelo (.pt), por ejemplo best.pt...")
    uploaded_model = files.upload()
    model_path = list(uploaded_model.keys())[0]
    print("Sube la imagen para predecir...")
    uploaded_image = files.upload()
    image_path = list(uploaded_image.keys())[0]
    return model_path, image_path


def run_prediction_imagen(model_path: str, image_path: str, conf=0.3, iou=0.5):
    """Predicción sobre una imagen y devuelve la imagen con bounding boxes."""
    model = YOLO(model_path)
    results = model(source=image_path, conf=conf, iou=iou, save=False)
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"No se pudo leer la imagen: {image_path}")
    for result in results:
        image = dibujar_detecciones(image, result, result.names)
    return image


def main():
    BASE_DIR = Path(__file__).resolve().parent

    if IN_COLAB:
        model_path, image_path = cargar_archivos_colab()
        print(f"Modelo: {model_path}, Imagen: {image_path}")
        image_out = run_prediction_imagen(model_path, image_path)
        import matplotlib.pyplot as plt
        image_rgb = cv2.cvtColor(image_out, cv2.COLOR_BGR2RGB)
        plt.figure(figsize=(12, 8))
        plt.imshow(image_rgb)
        plt.axis("off")
        plt.title("Predicción YOLO")
        plt.tight_layout()
        plt.show()
        out_path = Path(image_path).stem + "_prediccion.jpg"
        cv2.imwrite(out_path, image_out)
        print(f"Resultado guardado como: {out_path}")
        try:
            files.download(out_path)
        except Exception:
            pass
    else:
        # Local: tu modelo entrenado o COCO según USAR_MI_MODELO_ENTRENADO
        model_path, tipo = resolver_ruta_modelo(BASE_DIR)
        es_entrenado = "entrenado" in tipo
        print(f"Modelo: {model_path} ({tipo})")
        run_camara(model_path, es_entrenado)


if __name__ == "__main__":
    main()
