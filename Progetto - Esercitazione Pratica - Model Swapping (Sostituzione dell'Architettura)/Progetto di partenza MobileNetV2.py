import tensorflow as tf
import numpy as np
import requests
from PIL import Image
from io import BytesIO
import matplotlib.pyplot as plt

# Importazioni per MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image as keras_image

print("Librerie importate. Pronto per MobileNetV2.")

# URL dell'immagine di partenza (fragola)
# IMMAGINE_URL = "https://upload.wikimedia.org/wikipedia/commons/thumb/2/29/PerfectStrawberry.jpg/800px-PerfectStrawberry.jpg"
#non era più disponibile, cambiata

IMMAGINE_URL = "https://images.pexels.com/photos/7033807/pexels-photo-7033807.jpeg"
print(f"URL impostato: {IMMAGINE_URL}")

def carica_modello():
    """
    Carica la rete MobileNetV2 con pesi ImageNet.
    """
    print("[1/4] Caricamento del modello MobileNetV2 (pesi ImageNet)...")
    model = MobileNetV2(weights='imagenet', include_top=True)
    return model

def ottieni_e_processa_immagine(url):
    print(f"[2/4] Download e processing da: {url}...")
    
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(url, headers=headers)
    response.raise_for_status()
    img = Image.open(BytesIO(response.content)).convert("RGB")
    
    # MobileNetV2 usa 224x224 come standard
    img = img.resize((224, 224)) 
    x = keras_image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    
    # Preprocessing specifico per MobileNetV2
    x = preprocess_input(x)
    
    return x, img

def classifica_immagine(model, processed_image):
    print("[3/4] Classificazione in corso...")
    predictions = model.predict(processed_image)
    
    # Restituiamo le prime 3 classi più probabili
    results = decode_predictions(predictions, top=3)[0]
    
    return results

# --- Esecuzione (Main) ---
modello = carica_modello()
img_array, img_originale = ottieni_e_processa_immagine(IMMAGINE_URL)

plt.imshow(img_originale)
plt.axis('off')
plt.show()

risultati = classifica_immagine(modello, img_array)

print("\n[4/4] RISULTATI MobileNetV2 (Top-3):")
for i, (id_img, etichetta, prob) in enumerate(risultati):
    print(f"      {i+1}. {etichetta}: {prob*100:.2f}%")