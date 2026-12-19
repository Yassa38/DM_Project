import json
from pathlib import Path

import pandas as pd
import streamlit as st
import joblib

BASE = Path(__file__).parent

st.set_page_config(page_title="Diabetes Prediction", page_icon="🩺", layout="centered")


@st.cache_resource
def load_model():
    return joblib.load(BASE / "diabetes_model.pkl")


@st.cache_data
def load_info():
    path = BASE / "model_info.json"
    return json.loads(path.read_text()) if path.exists() else {}


try:
    model = load_model()
except FileNotFoundError:
    st.error("diabetes_model.pkl not found. Run the notebook first so the model is created next to app.py.")
    st.stop()

info = load_info()

st.title("🩺 Diabetes Prediction System")
st.write("Enter the patient's medical measurements to estimate the likelihood of diabetes.")

with st.sidebar:
    st.header("About the model")
    if info:
        st.write(f"**Algorithm:** {info['best_model']}")
        m = info["test_metrics"]
        st.write(f"Accuracy: {m['Accuracy']:.2f}")
        st.write(f"Recall: {m['Recall']:.2f}")
        st.write(f"F1 score: {m['F1']:.2f}")
        st.write(f"ROC AUC: {m['ROC AUC']:.2f}")
    st.caption("Trained on the Pima Indians Diabetes dataset (768 patients).")

with st.form("diabetes_form"):
    c1, c2 = st.columns(2)
    with c1:
        pregnancies = st.number_input("Pregnancies", 0, 20, 1, 1)
        glucose = st.number_input("Glucose (mg/dL)", 40, 300, 120, 1)
        blood_pressure = st.number_input("Blood Pressure - diastolic (mm Hg)", 20, 140, 70, 1)
        bmi = st.number_input("BMI", 10.0, 70.0, 28.0, 0.1)
    with c2:
        age = st.number_input("Age (years)", 18, 100, 30, 1)
        dpf = st.number_input("Diabetes Pedigree Function", 0.05, 2.5, 0.40, 0.01,
                              help="A score of how strongly diabetes runs in the family.")
        insulin = st.number_input("Insulin (mu U/ml)", 0, 900, 80, 1)
        skin = st.number_input("Skin Thickness (mm)", 0, 100, 20, 1)
    c1, c2 = st.columns(2)
    with c1:
        insulin_unknown = st.checkbox("Insulin value is unknown")
    with c2:
        skin_unknown = st.checkbox("Skin thickness value is unknown")
    submitted = st.form_submit_button("Predict", use_container_width=True)

if submitted:
    # Unknown values are sent as 0: the model's pipeline treats 0 as missing and imputes it.
    row = {
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": blood_pressure,
        "SkinThickness": 0 if skin_unknown else skin,
        "Insulin": 0 if insulin_unknown else insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": dpf,
        "Age": age,
    }
    X_new = pd.DataFrame([row])
    if hasattr(model, "feature_names_in_"):
        X_new = X_new[list(model.feature_names_in_)]

    try:
        pred = int(model.predict(X_new)[0])
        prob = float(model.predict_proba(X_new)[0][1])

        st.divider()
        st.subheader("Prediction Result")
        if pred == 1:
            st.warning("The model predicts a **higher likelihood of diabetes**.")
        else:
            st.success("The model predicts a **lower likelihood of diabetes**.")
        st.metric("Estimated probability of diabetes", f"{prob * 100:.1f}%")
        st.progress(prob)
        with st.expander("Values sent to the model"):
            st.dataframe(X_new, hide_index=True)
    except Exception as e:
        st.error(f"Prediction error: {e}")

st.divider()
st.caption(
    "Educational project only. This application is not a medical diagnostic tool "
    "and does not replace professional medical advice."
)
