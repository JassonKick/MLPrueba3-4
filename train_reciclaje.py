import os
import math
import zipfile
import shutil
import numpy as np
import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.layers import Input, Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# =========================
# CONFIG
# =========================
IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 1e-4

ZIP_NAME = "dataset_basura.zip"
BASE_DIR = "dataset_basura"
TRAIN_DIR = os.path.join(BASE_DIR, "train")
VAL_DIR = os.path.join(BASE_DIR, "validation")

MODEL_FILE = "modelo_reciclaje.keras"
LABELS_FILE = "labels.txt"

# =========================
# DATASET
# =========================
def preparar_dataset():
    # Si ya existe train/ y validation/, no tocamos nada
    if os.path.exists(TRAIN_DIR) and os.path.exists(VAL_DIR):
        print("Dataset encontrado. Usando carpetas existentes.")
        return True

    if not os.path.exists(ZIP_NAME):
        print(f"ERROR: No existe {ZIP_NAME}.")
        return False

    # Limpiar BASE_DIR para evitar enredos
    shutil.rmtree(BASE_DIR, ignore_errors=True)
    os.makedirs(BASE_DIR, exist_ok=True)

    try:
        with zipfile.ZipFile(ZIP_NAME, "r") as z:
            z.extractall(BASE_DIR)
        print("ZIP extraído.")
    except zipfile.BadZipFile:
        print("ERROR: ZIP corrupto.")
        shutil.rmtree(BASE_DIR, ignore_errors=True)
        return False

    # Caso típico: el zip venía con carpeta raíz extra
    # Si BASE_DIR contiene exactamente 1 carpeta y dentro está train/validation, aplanamos.
    items = [p for p in os.listdir(BASE_DIR) if not p.startswith(".")]
    if not (os.path.exists(TRAIN_DIR) and os.path.exists(VAL_DIR)) and len(items) == 1:
        maybe_root = os.path.join(BASE_DIR, items[0])
        if os.path.isdir(maybe_root):
            maybe_train = os.path.join(maybe_root, "train")
            maybe_val = os.path.join(maybe_root, "validation")
            if os.path.exists(maybe_train) and os.path.exists(maybe_val):
                # mover contenido hacia arriba
                for name in os.listdir(maybe_root):
                    shutil.move(os.path.join(maybe_root, name), os.path.join(BASE_DIR, name))
                shutil.rmtree(maybe_root, ignore_errors=True)
                print("Dataset aplanado (había carpeta raíz extra).")

    if not (os.path.exists(TRAIN_DIR) and os.path.exists(VAL_DIR)):
        print("ERROR: No se encontró la estructura esperada:")
        print("  dataset_basura/train y dataset_basura/validation")
        return False

    return True

# =========================
# GENERATORS
# =========================
def crear_generadores():
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode="nearest",
    )

    val_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

    train_gen = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode="binary",
        shuffle=True
    )

    val_gen = val_datagen.flow_from_directory(
        VAL_DIR,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode="binary",
        shuffle=False
    )

    if len(train_gen.class_indices) != 2:
        raise ValueError(f"Se esperaban 2 clases, encontré: {train_gen.class_indices}")

    print("Clases:", train_gen.class_indices)
    return train_gen, val_gen

# =========================
# MODEL
# =========================
def construir_modelo():
    base_model = MobileNetV2(
        input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
        include_top=False,
        weights="imagenet"
    )
    base_model.trainable = False

    inputs = Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3))
    x = base_model(inputs, training=False)
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.2)(x)
    x = Dense(128, activation="relu")(x)
    outputs = Dense(1, activation="sigmoid")(x)

    model = Model(inputs, outputs)
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")]
    )
    return model

def guardar_labels(class_indices: dict):
    # guardamos en orden de índice: 0, 1
    labels = [""] * len(class_indices)
    for name, idx in class_indices.items():
        labels[idx] = name
    with open(LABELS_FILE, "w", encoding="utf-8") as f:
        for lab in labels:
            f.write(lab + "\n")
    print(f"Labels guardadas en {LABELS_FILE}: {labels}")

# =========================
# MAIN
# =========================
def main():
    if not preparar_dataset():
        return

    train_gen, val_gen = crear_generadores()
    guardar_labels(train_gen.class_indices)

    model = construir_modelo()
    model.summary()

    checkpoint = ModelCheckpoint(
        MODEL_FILE,
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    )
    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )

    steps_per_epoch = math.ceil(train_gen.samples / BATCH_SIZE)
    val_steps = math.ceil(val_gen.samples / BATCH_SIZE)

    history = model.fit(
        train_gen,
        epochs=EPOCHS,
        steps_per_epoch=steps_per_epoch,
        validation_data=val_gen,
        validation_steps=val_steps,
        callbacks=[checkpoint, early_stop],
        verbose=1
    )

    print(f"Entrenamiento listo. Mejor modelo en: {MODEL_FILE}")

if __name__ == "__main__":
    # reproducibilidad básica
    np.random.seed(42)
    tf.random.set_seed(42)
    main()
