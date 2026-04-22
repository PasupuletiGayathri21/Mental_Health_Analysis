import streamlit as st
import numpy as np
import pickle
import re
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ✅ Load model
model = load_model("final_model.h5")

# ✅ Load tokenizer
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

# ✅ Load label encoder
with open("label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)

# ✅ Same as training
MAX_SEQUENCE_LENGTH = 100


# 🔥 Preprocessing (must match training)
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'http\S+', '', text)       # remove links
    text = re.sub(r'[^a-z\s]', '', text)      # remove special chars
    text = re.sub(r'\s+', ' ', text).strip()  # remove extra spaces
    return text


# 🔥 Prediction function
def predict_text(text):
    cleaned = preprocess_text(text)

    seq = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(seq, maxlen=MAX_SEQUENCE_LENGTH)

    pred = model.predict(padded, verbose=0)[0]

    confidence = np.max(pred)
    label = label_encoder.classes_[np.argmax(pred)]

    # 🔥 Rule-based correction (only if low confidence)
    if confidence < 0.6:
        if "suicide" in cleaned or "kill myself" in cleaned:
            return "very negative", confidence
        if "love" in cleaned or "happy" in cleaned:
            return "positive", confidence
        if "sad" in cleaned or "worried" in cleaned:
            return "negative", confidence

    return label, confidence


# 🎯 Streamlit UI
st.set_page_config(page_title="Mental Health Prediction", layout="centered")

st.title("🧠 Mental Health Sentiment Analyzer")
st.write("Enter a sentence and the model will predict the mental health sentiment.")

text = st.text_area("✍️ Enter your text:")

if st.button("Predict"):
    if text.strip() == "":
        st.warning("⚠️ Please enter text")
    else:
        result, confidence = predict_text(text)
        st.success(f"✅ Prediction: **{result}**")
        st.info(f"Confidence: {confidence:.2f}")