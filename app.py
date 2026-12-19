import json
from pathlib import Path

import pandas as pd
import streamlit as st
import joblib

BASE = Path(__file__).parent

st.set_page_config(page_title="Diabetes Prediction", page_icon="🩺", layout="centered")


@st.cache_data
def load_info():
    path = BASE / "model_info.json"
    return json.loads(path.read_text()) if path.exists() else {}


def retrain_model(info):
    """Rebuild the pipeline from diabetes.csv with the tuned settings saved in model_info.json.

    Used when diabetes_model.pkl is missing or was created with a different scikit-learn
    version than the one installed here (pickles are not portable across versions).
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    from preprocessing import ZERO_AS_MISSING, ZeroToNaN

    classifiers = {
        "KNN": (KNeighborsClassifier(), True),
        "Decision Tree": (DecisionTreeClassifier(random_state=42), False),
        "Random Forest": (RandomForestClassifier(random_state=42, n_jobs=-1), False),
        "Logistic Regression": (LogisticRegression(max_iter=2000, random_state=42), True),
    }
    clf, scale = classifiers[info.get("best_model", "Random Forest")]

    steps = [("zero_to_nan", ZeroToNaN(columns=ZERO_AS_MISSING)),
             ("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", clf))
    pipe = Pipeline(steps)

    params = {k: (None if v == "None" else v) for k, v in info.get("best_params", {}).items()}
    pipe.set_params(**params)

    df = pd.read_csv(BASE / "diabetes.csv")
    X, y = df.drop(columns="Outcome"), df["Outcome"]
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    pipe.fit(X_train, y_train)
    return pipe


@st.cache_resource(show_spinner="Preparing the model...")
def load_model():
    try:
        return joblib.load(BASE / "diabetes_model.pkl")
    except Exception:
        # Missing file or scikit-learn version mismatch -> rebuild and overwrite the pickle
        pipe = retrain_model(load_info())
        try:
            joblib.dump(pipe, BASE / "diabetes_model.pkl")
        except OSError:
            pass
        return pipe


try:
    model = load_model()
except Exception as e:
    st.error(
        "Could not load or rebuild the model. Make sure diabetes.csv, preprocessing.py and "
        f"model_info.json are in the same folder as app.py.\n\nDetails: {e}"
    )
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
