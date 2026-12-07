import streamlit as st
import numpy as np
import joblib

st.set_page_config(page_title="Banknote Authentication", page_icon="💵", layout="centered")

model = joblib.load("knn_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("💵 Banknote Authentication System")
st.write("Enter the Wavelet Transform measurements of a banknote image to check if it is **Genuine** or **Forged**.")

st.divider()

col1, col2 = st.columns(2)
with col1:
    variance = st.number_input("Variance", value=3.6216, format="%.4f")
    skewness = st.number_input("Skewness", value=8.6661, format="%.4f")

with col2:
    curtosis = st.number_input("Curtosis", value=-2.8073, format="%.4f")
    entropy = st.number_input("Entropy", value=-0.4469, format="%.4f")

if st.button("Authenticate Banknote", type="primary", use_container_width=True):
    features = np.array([[variance, skewness, curtosis, entropy]])
    scaled_features = scaler.transform(features)
    prediction = model.predict(scaled_features)[0]
    probs = model.predict_proba(scaled_features)[0]

    st.divider()
    if prediction == 0:
        st.success(f"✅ **GENUINE BANKNOTE** (Confidence: {probs[0]*100:.1f}%)")
    else:
        st.error(f"🚨 **FORGED / COUNTERFEIT BANKNOTE** (Confidence: {probs[1]*100:.1f}%)")