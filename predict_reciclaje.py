import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from PIL import Image

IMG_HEIGHT = 224
IMG_WIDTH = 224

MODEL_FILE = "modelo_reciclaje.keras"
LABELS_FILE = "labels.txt"

def cargar_labels():
    if not os.path.exists(LABELS_FILE):
        raise FileNotFoundError(f"No existe {LABELS_FILE}. Entrena primero con train_reciclaje.py")
    with open(LABELS_FILE, "r", encoding="utf-8") as f:
        labels = [line.strip() for line in f.readlines() if line.strip()]
    if len(labels) != 2:
        raise ValueError(f"labels.txt debe tener 2 líneas (clase0 y clase1). Tiene: {labels}")
    return labels  # [clase_0, clase_1]

def predecir(image_path: str):
    if not os.path.exists(MODEL_FILE):
        raise FileNotFoundError(f"No existe {MODEL_FILE}. Entrena primero con train_reciclaje.py")
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"No existe la imagen: {image_path}")

    labels = cargar_labels()
    model = load_model(MODEL_FILE)

    img = Image.open(image_path).convert("RGB").resize((IMG_HEIGHT, IMG_WIDTH))
    x = img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)

    p = float(model.predict(x, verbose=0)[0][0])  # prob de clase 1
    pred_label = labels[1] if p >= 0.5 else labels[0]
    conf = p if p >= 0.5 else (1 - p)

    print(f"Imagen: {image_path}")
    print(f"Predicción: {pred_label}")
    print(f"Confianza: {conf:.2%} (p_clase1={p:.4f})")

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Uso: python predict_reciclaje.py /ruta/a/imagen.jpg")
        raise SystemExit(1)

    predecir(sys.argv[1])
