# ==============================================================================
# CLASIFICADOR DE RECICLAJE CON DEEP LEARNING (TRANSFER LEARNING)
# Script Python autónomo basado en el notebook de Google Colab.
#
# Uso:
# 1. Asegúrate de tener instalado Python 3, TensorFlow, Pillow y Matplotlib.
#    pip install tensorflow pillow matplotlib
# 2. Coloca el archivo comprimido 'dataset_basura.zip' en el mismo directorio.
# 3. Ejecuta el script: python clasificador_reciclaje.py
# ==============================================================================

import os
import zipfile
import shutil
import io
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.layers import Dense, Dropout, Input, GlobalAveragePooling2D
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from PIL import Image

# ==============================================================================
# CONFIGURACIÓN GENERAL
# ==============================================================================
IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.0001
BASE_DIR = 'dataset_basura'
TRAIN_DIR = os.path.join(BASE_DIR, 'train')
VAL_DIR = os.path.join(BASE_DIR, 'validation')
MODEL_FILE = "modelo_reciclaje_pro.keras"

# Variables globales para los generadores de datos
train_generator = None
validation_generator = None

# ==============================================================================
# GESTIÓN DE DATOS Y EXTRACCIÓN
# Se incluye el manejo de errores de ZIP corrupto (BadZipFile).
# ==============================================================================
def preparar_dataset_agrupado():
    """
    Verifica si el dataset está descomprimido, si no, lo extrae de 'dataset_basura.zip'.
    """
    global train_generator, validation_generator

    print("--- 1. Verificando y preparando el dataset... ---")

    # ----------------------------------------------------
    # A. Verificación de existencia del directorio de trabajo
    # ----------------------------------------------------
    if os.path.exists(TRAIN_DIR) and os.path.exists(VAL_DIR):
        print("--- Directorio de datos (train y validation) encontrado. Usando datos existentes. ---")
    else:
        # ----------------------------------------------------
        # B. Proceso de descompresión
        # ----------------------------------------------------
        local_zip = 'dataset_basura.zip'
        if os.path.exists(local_zip):
            print(f"--- Zip '{local_zip}' detectado. Descomprimiendo... ---")

            # Limpiar el directorio anterior si existe para evitar conflictos
            if os.path.exists(BASE_DIR):
                try:
                    shutil.rmtree(BASE_DIR)
                    print(f"Directorio '{BASE_DIR}' anterior limpiado.")
                except OSError as e:
                    print(f"Error al limpiar directorio: {e}")

            os.makedirs(BASE_DIR, exist_ok=True)
            try:
                with zipfile.ZipFile(local_zip, 'r') as zip_ref:
                    zip_ref.extractall(BASE_DIR)
                print("--- Descompresión completada exitosamente. ---")

            except zipfile.BadZipFile:
                print("\n!!! ERROR CRÍTICO: El archivo ZIP es inválido, incompleto o corrupto.")
                print("Por favor, revisa que 'dataset_basura.zip' sea un ZIP válido.")
                # Limpiar el directorio base creado para evitar problemas
                shutil.rmtree(BASE_DIR, ignore_errors=True)
                return False # Indica fallo en la preparación

            # Comprobación de estructura post-extracción
            if not (os.path.exists(TRAIN_DIR) and os.path.exists(VAL_DIR)):
                print("\n!!! ADVERTENCIA: La estructura esperada no se encontró directamente.")
                print("Asegúrate de que el zip NO tenga una carpeta raíz extra. La ruta esperada es:")
                print(f"'{BASE_DIR}/train' y '{BASE_DIR}/validation'")
        else:
            print(f"!!! ERROR: No se encontró el archivo '{local_zip}'.")
            print("Por favor, sube tu dataset preparado y comprimido con ese nombre.")
            return False # Indica fallo en la preparación
    
    return True # Indica éxito en la preparación

# ==============================================================================
# AUMENTO DE DATOS Y GENERADORES
# ==============================================================================
def configurar_generadores():
    """
    Configura y crea los generadores de datos para entrenamiento y validación.
    """
    global train_generator, validation_generator

    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=40,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )

    val_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

    print("\n--- 2. Cargando imágenes con ImageDataGenerator ---")
    try:
        train_generator = train_datagen.flow_from_directory(
            TRAIN_DIR,
            target_size=(IMG_HEIGHT, IMG_WIDTH),
            batch_size=BATCH_SIZE,
            class_mode='binary'
        )

        validation_generator = val_datagen.flow_from_directory(
            VAL_DIR,
            target_size=(IMG_HEIGHT, IMG_WIDTH),
            batch_size=BATCH_SIZE,
            class_mode='binary'
        )
        print(f"Etiquetas detectadas: {train_generator.class_indices}")
        return True
    except Exception as e:
        print(f"\nERROR: No se pudieron cargar las imágenes del directorio {TRAIN_DIR} o {VAL_DIR}.")
        print("Asegúrate de que tus carpetas 'train/reciclable' y 'train/no_reciclable' (o similares) existan y contengan imágenes.")
        print(f"Error detallado: {e}")
        return False

# ==============================================================================
# ARQUITECTURA DEL MODELO
# ==============================================================================
def construir_modelo_transferencia():
    """
    Crea un modelo de Transfer Learning utilizando MobileNetV2.
    """
    print("\n--- 3. Construyendo modelo (MobileNetV2 Transfer Learning) ---")
    
    # Modelo base MobileNetV2 pre-entrenado en ImageNet
    base_model = MobileNetV2(input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
                             include_top=False, # Excluir las capas de clasificación superiores
                             weights='imagenet')
    
    # Congelar el modelo base
    base_model.trainable = False

    # Definir la arquitectura de clasificación final (Head)
    inputs = Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3))
    # Usar el modelo base en modo de inferencia (training=False)
    x = base_model(inputs, training=False)
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.2)(x)
    x = Dense(128, activation='relu')(x)
    # Una sola neurona con activación sigmoid para clasificación binaria
    outputs = Dense(1, activation='sigmoid')(x)

    model = Model(inputs, outputs)

    model.compile(optimizer=Adam(learning_rate=LEARNING_RATE),
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    
    model.summary()
    return model

# ==============================================================================
# ENTRENAMIENTO
# ==============================================================================
def entrenar_modelo(model):
    """
    Entrena el modelo con los callbacks definidos.
    """
    print("\n--- 4. Iniciando el entrenamiento ---")

    checkpoint = ModelCheckpoint(MODEL_FILE, monitor='val_accuracy', save_best_only=True, verbose=1)
    early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

    history = model.fit(
        train_generator,
        steps_per_epoch=train_generator.samples // BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=validation_generator,
        validation_steps=validation_generator.samples // BATCH_SIZE,
        callbacks=[checkpoint, early_stop],
        verbose=1
    )
    return history

# ==============================================================================
# PREDICCIÓN Y VISUALIZACIÓN
# ==============================================================================
def graficar_resultados(history):
    """
    Grafica la precisión y la pérdida (loss) del entrenamiento y la validación.
    """
    print("\n--- 5. Graficando resultados ---")
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs_range = range(len(acc))

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy')
    plt.plot(epochs_range, val_acc, label='Validation Accuracy')
    plt.title('Exactitud')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Loss')
    plt.plot(epochs_range, val_loss, label='Val Loss')
    plt.title('Pérdida (Indica Overfitting si Loss es mucho menor que Val Loss)')
    plt.legend()
    plt.show()

def predecir_imagen_desde_ruta(image_path):
    """
    Carga una imagen desde una ruta, la preprocesa y realiza una predicción.
    
    Requiere que 'train_generator' esté globalmente definido para obtener
    las etiquetas (class_indices).
    """
    if train_generator is None or not train_generator.class_indices:
        print("Error: Los generadores de datos no están inicializados. Entrena el modelo primero.")
        return

    print(f"\n--- Analizando imagen: {image_path} ---")

    if not os.path.exists(MODEL_FILE):
        print(f"Error: No se encontró el modelo guardado en '{MODEL_FILE}'. Entrena primero.")
        return

    try:
        # Cargar el modelo guardado con la mejor precisión
        final_model = load_model(MODEL_FILE)

        # Cargar y preprocesar la imagen
        img = Image.open(image_path).resize((IMG_HEIGHT, IMG_WIDTH))
        x = img_to_array(img)
        x = np.expand_dims(x, axis=0) # Añadir dimensión de lote
        x = preprocess_input(x) # Preprocesar MobileNetV2

        prediction = final_model.predict(x)[0][0]

        # Mapear el resultado
        indices = train_generator.class_indices
        # Invertir el diccionario para mapear índice -> nombre de clase
        labels = {v: k for k, v in indices.items()} 

        # Clasificación binaria: si es > 0.5, es la clase 1 (generalmente 'reciclable')
        resultado = labels[1] if prediction > 0.5 else labels[0]
        probabilidad = prediction if prediction > 0.5 else 1 - prediction

        # Mostrar la imagen y el resultado
        plt.imshow(img)
        plt.axis('off')
        plt.title(f"Predicción: {resultado.upper()} ({probabilidad:.2%} de confianza)")
        plt.show()

        print(f"Predicción Final: {resultado.upper()}")

    except FileNotFoundError:
        print(f"Error: No se encontró la imagen en la ruta: {image_path}")
    except Exception as e:
        print(f"Error al procesar la imagen o al cargar el modelo: {e}")


# ==============================================================================
# FUNCIÓN PRINCIPAL DE EJECUCIÓN
# ==============================================================================
def main():
    """
    Función principal que orquesta la ejecución del script.
    """
    # 1. Preparar el dataset (extraer de ZIP)
    if not preparar_dataset_agrupado():
        print("\nEl programa no puede continuar sin un dataset válido.")
        return

    # 2. Configurar los generadores de datos
    if not configurar_generadores():
        print("\nEl programa no puede continuar sin cargar correctamente las imágenes.")
        return
    
    # 3. Construir el modelo
    model = construir_modelo_transferencia()

    # 4. Entrenar el modelo
    history = entrenar_modelo(model)

    # 5. Evaluar y mostrar resultados
    graficar_resultados(history)

    # 6. Ejemplo de predicción (asume que tienes una imagen de prueba)
    # DEBES CAMBIAR 'ruta/a/tu/imagen_prueba.jpg' por una ruta real en tu PC
    print("\n==================================================================")
    print("DEMO DE PREDICCIÓN:")
    print("Para probar la predicción, debes tener una imagen en tu sistema.")
    print("Cambia la variable 'test_image_path' en el código para probar.")
    print("==================================================================")
    
    # --- EJEMPLO DE RUTA (DEBES MODIFICAR ESTO) ---
    test_image_path = os.path.join(BASE_DIR, 'train', 'reciclable', 'imagen_ejemplo.jpg') 
    
    if os.path.exists(test_image_path):
        predecir_imagen_desde_ruta(test_image_path)
    else:
        print(f"ADVERTENCIA: No se pudo ejecutar la demo. Archivo de prueba no encontrado en: {test_image_path}")


if __name__ == "__main__":
    main()