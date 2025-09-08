import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image

# carregar modelo treinado
model = tf.keras.models.load_model(
    'cats_vs_dogs_model.h5')

# Função para carregar e prever uma imagem


def predict_image(img_path, model, img_size=(224, 224)):
    # carrega normaliza e redimensiona
    img = image.load_img(img_path, target_size=img_size)
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # previsão
    prediction = model.predict(img_array)[0][0]
    class_names = ['Cat', 'Dog']
    predicted_class = class_names[int(prediction > 0.5)]

    # resultado
    plt.imshow(img)
    plt.axis("off")
    plt.title(f"Predição: {predicted_class} ({prediction:.2f})")
    plt.show()

    return predicted_class


# Com imagem do drivee
nome_do_arquivo = input("escreva o nome do arquivo com extensão: \n")
img_path = f"teste/{nome_do_arquivo}"  # caminho da imagem
# chama a função e carrega o caminho como parâmertro
resultado = predict_image(img_path, model)
print("Resultado:", resultado)
