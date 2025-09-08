# Imports
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# Montar o Drive
# from google.colab import drive
# drive.mount('/content/drive')

# Caminho do dataset em MyDrive (google)
# dataset_dir = "/content/drive/MyDrive/PetImages"
dataset_dir = "PetImages"
print(dataset_dir)

# Pré-processamento

img_size = (224, 224)
batch_size = 32

datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_ds = datagen.flow_from_directory(
    dataset_dir,
    target_size=img_size,
    batch_size=batch_size,
    subset='training',
    class_mode='binary'
)

val_ds = datagen.flow_from_directory(
    dataset_dir,
    target_size=img_size,
    batch_size=batch_size,
    subset='validation',
    class_mode='binary'
)

# Modelo pré-treinado (MobileNetV2)
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False

model = tf.keras.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(1, activation='sigmoid')  # função de ativação
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Treinamento
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=5  # epochs
)

# Avaliação
loss, acc = model.evaluate(val_ds)
print(f"Acurácia: {acc*100:.2f}%")

# Salvando modelo retreinado
model.save('cats_vs_dogs_model.h5')
