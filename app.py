import streamlit as st
import numpy as np
import pickle
import re
import os
import requests
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# 🔥 Google Drive direct link
MODEL_URL = "https://drive.google.com/uc?id=1-EMkIIZN_A5Fif7IghXvYtcXe2uTQlVX"

# 🔥 Download model BEFORE loading
def download_model():
    if not os.path.exists("final_model.h5"):
        with st.spinner("Downloading model... Please wait"):
            r = requests.get(MODEL_URL)
            with open("final_model.h5", "wb") as f:
                f.write(r.content)

# ✅ First download
download_model()

# ✅ Then load model
model = load_model("final_model.h5")

# ✅ Load tokenizer
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

# ✅ Load label encoder
with open("label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)

MAX_SEQUENCE_LENGTH = 100


# 🔥 Preprocessing
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# 🔥 Prediction function
def predict_text(text):
    cleaned = preprocess_text(text)

    seq = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(seq, maxlen=MAX_SEQUENCE_LENGTH)

    pred = model.predict(padded, verbose=0)[0]

    confidence = np.max(pred)
    label = label_encoder.classes_[np.argmax(pred)]

    return label, confidence


# 🎯 UI
st.set_page_config(page_title="Mental Health Prediction", layout="centered")

st.title("🧠 Mental Health Prediction App")

text = st.text_area("Enter your text:")

if st.button("Predict"):
    if text.strip() == "":
        st.warning("Please enter text")
    else:
        result, confidence = predict_text(text)
        st.success(f"Prediction: {result}")
        st.info(f"Confidence: {confidence:.2f}")
