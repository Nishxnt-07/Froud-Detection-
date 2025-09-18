# Fraud Detection System (Credit Card Transactions)

End-to-end, portfolio-ready project for **Data Scientist / ML Engineer** roles.  
Handles **extreme class imbalance**, compares **ML vs Anomaly Detection**, adds **explainability**, and ships with a **Streamlit app**.

---

## ✨ Features
- Clean preprocessing: robust scaling of `Amount` & `Time`
- Imbalanced learning with **SMOTE**
- Models compared: **Logistic Regression**, **Random Forest**, **(optional) XGBoost**, and **Isolation Forest** (anomaly detection baseline)
- Rich evaluation: **ROC-AUC**, **PR-AUC**, **Precision**, **Recall**, **F1**, and confusion matrices
- **Permutation Importance** for interpretability (no heavy deps)
- **Streamlit app**: upload CSV and get fraud probability + explanations
- GitHub-ready structure and scripts

---

## 📦 Project Structure
```
fraud-detection-system/
├─ app/
│  └─ streamlit_app.py
├─ data/
│  └─ creditcard.csv          # (add this file)
├─ models/
│  ├─ best_model.joblib       # (created by training)
│  └─ meta.json               # (training metadata)
├─ reports/
│  └─ figures/
├─ src/
│  ├─ train_pipeline.py
│  ├─ evaluate.py
│  ├─ utils.py
│  └─ eda_quickstart.py
├─ requirements.txt
└─ README.md
```

---

## 🗂️ Dataset
Use the public **Credit Card Fraud Detection** dataset by ULB (Kaggle).  
Kaggle page: https://www.kaggle.com/mlg-ulb/creditcardfraud  
Download `creditcard.csv` to the `data/` folder.

> Note: The dataset already contains PCA-transformed features `V1..V28`, plus `Time`, `Amount`, and `Class` (target).

---

## ⚙️ Setup
```bash
# 1) Create & activate a virtual env (recommended)
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 2) Install requirements
pip install -r requirements.txt
```

---

## 🚀 Train
```bash
# From the project root (where README.md lives)
python -m src.train_pipeline
```

- Saves **best_model.joblib** and **meta.json** in `models/`  
- Writes evaluation plots in `reports/figures/`

---

## ▶️ Run the App
```bash
streamlit run app/streamlit_app.py
```
- Upload a CSV with the same columns as the training data (e.g., `creditcard.csv`).
- Get fraud probabilities, thresholded predictions, and feature contributions (via permutation importance).

---

## 📝 Notes
- XGBoost is optional. If it isn't installed, the training script will skip it gracefully.
- For speed/memory-limited machines, reduce `n_estimators` in RandomForest within `src/train_pipeline.py`.

---

## 📣 Portfolio Tips
- Add screenshots from `reports/figures/` to your README.
- Write a short blog post describing your approach and results.
- Push this project to GitHub and pin it to your profile.
