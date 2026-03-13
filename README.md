## Proyecto YOLO – Entrenamiento y Predicción de “knight”

Este proyecto contiene todo lo necesario para **entrenar un modelo YOLOv8 en Google Colab** y **usar el modelo entrenado para hacer predicciones**, tanto en Colab como en un ordenador local con cámara.

- **Entrenamiento en Colab**: cuaderno `yolo_train.ipynb`.
- **Configuración de datos**: archivo `google_colab_config.yaml`.
- **Predicción / inferencia**: script `script_3_yolo_predict_colab.py`.

---

### 1. Requisitos

- **Python 3.8+** (para usar el script de predicción en local).
- Librerías principales (local):
  - `ultralytics`
  - `opencv-python`
  - `matplotlib`

Instalación recomendada en local:

```bash
pip install ultralytics opencv-python matplotlib
```

En **Google Colab**, el propio cuaderno `yolo_train.ipynb` ya incluye la instalación de `ultralytics` con:

```python
!pip install ultralytics
```

---

### 2. Estructura básica del proyecto

- `yolo_train.ipynb`: cuaderno de Google Colab para preparar datos y entrenar YOLOv8.
- `google_colab_config.yaml`: configuración de YOLO con la información de rutas y clases.
- `script_3_yolo_predict_colab.py`: script de predicción con un modelo YOLOv8 entrenado.
- `.gitignore`: fichero para ignorar el entorno virtual `.venv` y otros artefactos.

---

### 3. Entrenamiento del modelo en Google Colab

En el cuaderno `yolo_train.ipynb` se siguen, de forma general, estos pasos:

1. **Montar Google Drive**  
   Se monta el Drive en `/content/gdrive` y se define `ROOT_DIR`, por ejemplo:

   ```python
   ROOT_DIR = '/content/gdrive/MyDrive/yolo_tarea'
   ```

2. **Instalar dependencias y preparar carpetas**  
   - Se instala `ultralytics`.
   - Se organizan las imágenes y etiquetas en la estructura esperada por YOLO:
     - `images/train`, `images/val`
     - `labels/train`, `labels/val`
   - Los datos originales se toman de carpetas como:
     - `Knight` (imágenes)
     - `CaballosTxt` (ficheros `.txt` con anotaciones YOLO).

3. **División de datos en train/val**  
   Se buscan pares válidos *(imagen, label)* y se reparten en:
   - **Entrenamiento**: ~80 % de las imágenes.
   - **Validación**: ~20 % de las imágenes.

4. **Generación del archivo de configuración YAML**  
   El cuaderno crea automáticamente `google_colab_config.yaml` en `ROOT_DIR`, con información de:
   - Ruta base (`path`)
   - Subcarpetas `images/train` y `images/val`
   - Número de clases (`nc = 1`)
   - Nombres de las clases (`0: knight`).

5. **Entrenamiento con YOLOv8**  
   Se carga un modelo base (`yolov8n.yaml`) y se entrena, por ejemplo:

   ```python
   from ultralytics import YOLO
   model = YOLO("yolov8n.yaml")
   results = model.train(
       data=os.path.join(ROOT_DIR, "google_colab_config.yaml"),
       epochs=50
   )
   ```

   El entrenamiento genera una carpeta `runs/detect/train` con:
   - Pesos entrenados (`best.pt`, `last.pt`, etc.).
   - Gráficas y resultados del entrenamiento.

6. **Copiar los resultados a Google Drive**  
   Finalmente se copian los resultados a tu carpeta en Drive (`ROOT_DIR`), para poder descargar los pesos entrenados.

---

### 4. Uso del script de predicción (`script_3_yolo_predict_colab.py`)

El script soporta dos modos de uso:

- **Modo local (PC)**: usa la **cámara web** para hacer detección en tiempo real.
- **Modo Google Colab**: carga un **modelo `.pt`** y una **imagen** para hacer la predicción.

El propio script detecta si está en Colab o en un entorno local comprobando si se puede importar `google.colab`.

#### 4.1. Uso en local (PC)

1. **Colocar el modelo entrenado**
   - Copia tu modelo entrenado (`best.pt` o `last_custom.pt`) en una de estas rutas:
     - Mismo directorio que el script:
       - `best.pt` o `last_custom.pt`
     - Carpeta `modelos` al lado del script:
       - `modelos/best.pt` o `modelos/last_custom.pt`
   - Si no se encuentra ningún modelo entrenado, el script utilizará `yolov8n.pt` (modelo COCO).

2. **Revisar/ajustar parámetros en el script**
   Dentro de `script_3_yolo_predict_colab.py` puedes modificar:
   - `CAMARA_ID`: índice de la cámara (por defecto `0`).
   - `USAR_MI_MODELO_ENTRENADO = True/False`: para forzar el uso de tu modelo entrenado o del modelo COCO.
   - `CONF_ENTRENADO` y `CONF_COCO`: umbrales de confianza para las detecciones.

3. **Ejecutar el script**

   ```bash
   python script_3_yolo_predict_colab.py
   ```

4. **Interacción**
   - Se abrirá una ventana con la captura de la webcam y las detecciones (bounding boxes + etiqueta + confianza).
   - Para salir de la cámara, pulsa **`q`** o **`ESC`**.

#### 4.2. Uso en Google Colab

1. **Subir el script y configurar el entorno**
   - Sube `script_3_yolo_predict_colab.py` a Colab (o copia el contenido en una celda).
   - Instala las dependencias necesarias (si no las tienes ya):

     ```python
     !pip install ultralytics opencv-python matplotlib
     ```

2. **Ejecución**
   - Al ejecutar `main()` dentro del script en Colab:
     - Se pedirá que subas primero el archivo del **modelo `.pt`** (por ejemplo, el `best.pt` entrenado en el cuaderno).
     - Después, se te pedirá subir la **imagen** sobre la que quieres hacer la predicción.

3. **Resultados**
   - Se mostrará la imagen resultante con las detecciones usando `matplotlib`.
   - Se guardará una copia con sufijo `_prediccion.jpg`.
   - El script intentará ofrecer la **descarga automática** del archivo resultante.

---

### 5. Notas sobre los ficheros ignorados (.gitignore)

En este proyecto se incluye un `.gitignore` que:

- Ignora el entorno virtual local (`.venv`, `venv`, `env`).
- Ignora ficheros temporales de Python (`__pycache__`, `*.pyc`, etc.).
- Ignora checkpoints de Jupyter (`.ipynb_checkpoints`).
- Ignora **pesos de modelos grandes** (`*.pt`, `*.onnx`, etc.) y carpetas de resultados como `runs/`.

La idea es que el repositorio sólo contenga:

- Código fuente (`.py`, `.ipynb`).
- Archivos de configuración (`.yaml`).
- Documentación (`README.md`),

dejando fuera archivos grandes o generados automáticamente durante el entrenamiento o la inferencia.

