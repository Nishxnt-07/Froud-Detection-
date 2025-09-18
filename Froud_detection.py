
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path

# ======================
# Paths & Config
# ======================
ROOT = Path(os.getcwd())
MODEL_PATH = ROOT / "models" / "best_model.joblib"
META_PATH = ROOT / "models" / "meta.json"

st.set_page_config(page_title="💳 Fraud Detection System", layout="wide")
st.title("💳 Fraud Detection System")

# ======================
# Load Model with Caching
# ======================
@st.cache_resource
def load_model(path: Path):
    return joblib.load(path)

if not MODEL_PATH.exists():
    st.error("❌ Model not found. Please run training first: `python -m src.train_pipeline`")
    st.stop()
else:
    model = load_model(MODEL_PATH)
    st.success("✅ Model loaded successfully.")

# ======================
# Metadata Display
# ======================
col1, col2 = st.columns(2)
with col1:
    st.subheader("How to Use")
    st.markdown("""
    1. Train the model once: `python -m src.train_pipeline`  
    2. Upload a CSV with **same schema** as training data.  
    3. Adjust threshold to balance **Precision** vs **Recall**.
    """)
with col2:
    if META_PATH.exists():
        st.json(pd.read_json(META_PATH).to_dict())
    else:
        st.info("ℹ️ No metadata found. Proceeding without it.")

# ======================
# Threshold Slider
# ======================
threshold = st.sidebar.slider(
    "Decision Threshold", 0.0, 1.0, 0.5, 0.01, key="threshold"
)

# ======================
# Prediction Function
# ======================
def predict_df(df: pd.DataFrame) -> pd.DataFrame:
    proba = model.predict_proba(df)[:, 1]
    pred = (proba >= threshold).astype(int)
    df_out = df.copy()
    df_out["fraud_proba"] = proba
    df_out["fraud_pred"] = pred
    return df_out

# ======================
# File Upload
# ======================
uploaded = st.file_uploader(
    "📂 Upload CSV (must include V1..V28, Time, Amount):", type=["csv"]
)

if uploaded is not None:
    df = pd.read_csv(uploaded)
    st.write("🔍 Preview of Uploaded Data:", df.head())

    # ======================
    # Validate Columns
    # ======================
    required_cols = ['Time', 'Amount'] + [f'V{i}' for i in range(1, 29)]
    missing_cols = [col for col in required_cols if col not in df.columns]

    if missing_cols:
        st.error(f"❌ Missing required columns: {missing_cols}")
    else:
        try:
            preds = predict_df(df)
            st.success("✅ Predictions generated.")
            st.write(preds.head())

            # Save predictions to CSV
            pred_path = ROOT / "reports" / "predictions.csv"
            os.makedirs(pred_path.parent, exist_ok=True)
            preds.to_csv(pred_path, index=False)

            with open(pred_path, "rb") as f:
                st.download_button(
                    "⬇️ Download Predictions CSV",
                    f,
                    file_name="predictions.csv"
                )
        except Exception as e:
            st.error(f"Prediction failed: {e}")

st.markdown("---")
st.caption("💡 Tip: Lower threshold → higher recall; Higher threshold → higher precision.")



