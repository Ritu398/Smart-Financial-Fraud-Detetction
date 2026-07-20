import pandas as pd
import streamlit as st
import joblib
import numpy as np

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="AI Financial Fraud Detection",
    page_icon="💳",
    layout="wide"
)

# -----------------------------
# Load Model
# -----------------------------
model = joblib.load("models/fraud_model.pkl")

# Load dataset
df = pd.read_csv("dataset/creditcard.csv")

# -----------------------------
# Header
# -----------------------------
st.title("💳 AI Financial Fraud Detection System")
st.markdown(
    "Detect fraudulent credit card transactions using a trained Machine Learning model."
)

st.divider()

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.title("Project Information")

st.sidebar.success("Model : Random Forest")

st.sidebar.write("Dataset : Kaggle Credit Card Fraud Detection")

st.sidebar.write("Algorithm : Random Forest Classifier")

st.sidebar.write("Developer : Rameez Akhtar")

# -----------------------------
# Input Section
# -----------------------------
# -----------------------------
# Sample Selection
# -----------------------------
st.subheader("Choose a Sample Transaction")

col1, col2 = st.columns(2)

sample = None

with col1:
    if st.button("✅ Load Genuine Sample"):
        sample = df[df["Class"] == 0].sample(1)

with col2:
    if st.button("🚨 Load Fraud Sample"):
        sample = df[df["Class"] == 1].sample(1)

# -----------------------------
# Display Prediction
# -----------------------------
if sample is not None:

    actual = sample["Class"].values[0]

    X = sample.drop("Class", axis=1)

    st.success("Sample Loaded Successfully!")

    st.subheader("Transaction Details")

    st.dataframe(X)

    prediction = model.predict(X)[0]

    probability = model.predict_proba(X)[0]

    st.divider()

    st.subheader("Prediction Result")

    st.write(
        f"**Actual Transaction:** {'🚨 Fraud' if actual == 1 else '✅ Genuine'}"
    )

    if prediction == 1:
        st.error("🚨 Model Prediction: Fraud Transaction")
    else:
        st.success("✅ Model Prediction: Genuine Transaction")

    st.metric(
        "Fraud Probability",
        f"{probability[1]*100:.2f}%"
    )

    st.progress(float(probability[1]))

    st.metric(
        "Genuine Probability",
        f"{probability[0]*100:.2f}%"
    )

    st.progress(float(probability[0]))