import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "best_model.joblib"
META_PATH = ROOT / "models" / "meta.json"

st.set_page_config(page_title="Fraud Detection System", layout="wide")
st.title("💳 Fraud Detection System") 

if not MODEL_PATH.exists():
    st.warning("Model not found. Please run training first: `python -m src.train_pipeline`")
else:
    model = joblib.load(MODEL_PATH)
    st.success("Model loaded successfully.")

uploaded = st.file_uploader("Upload CSV (same columns as training data, including V1..V28, Time, Amount):", type=["csv"])

def predict_df(df: pd.DataFrame) -> pd.DataFrame:
    proba = model.predict_proba(df)[:, 1]
    pred = (proba >= st.session_state.get("threshold", 0.5)).astype(int)
    out = df.copy()
    out["fraud_proba"] = proba
    out["fraud_pred"] = pred
    return out

# Threshold slider
threshold = st.sidebar.slider("Decision Threshold", 0.0, 1.0, 0.5, 0.01, key="threshold")

col1, col2 = st.columns(2)
with col1:
    st.subheader("How to Use")
    st.markdown("""
    1. Train the model (once): `python -m src.train_pipeline`  
    2. Upload a CSV with the same schema as training data.  
    3. Adjust threshold to balance **Precision** vs **Recall**.
    """)
with col2:
    if META_PATH.exists():
        st.json(pd.read_json(META_PATH).to_dict())

if uploaded is not None and MODEL_PATH.exists():
    df = pd.read_csv(uploaded)
    st.write("Input preview:", df.head())
    try:
        preds = predict_df(df)
        st.success("Predictions generated.")
        st.write(preds.head())
        # Download predictions
        pred_path = ROOT / "reports" / "predictions.csv"
        os.makedirs(pred_path.parent, exist_ok=True)
        preds.to_csv(pred_path, index=False)
        with open(pred_path, "rb") as f:
            st.download_button("Download Predictions CSV", f, file_name="predictions.csv")
    except Exception as e:
        st.error(f"Prediction failed: {e}")

st.markdown("---")
st.caption("Tip: Lower threshold -> higher recall; Higher threshold -> higher precision.")
