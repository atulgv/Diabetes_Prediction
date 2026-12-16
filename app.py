import streamlit as st
import joblib
import numpy as np

# Load model
model = joblib.load("diabetes_model.pkl")
scaler = joblib.load('scaler.pkl')

st.set_page_config(
    page_title="Diabetes Prediction",
    page_icon="🩺",
    layout="centered"
)

st.title("🩺 Diabetes Prediction System")
st.write("Enter patient details and click Predict.")

# Input Fields

st.subheader("Patient Information")

gender = st.selectbox(
    "Gender",
    ["Female", "Male"]
)


age = st.number_input(
    "Age (Years)",
    min_value=18,
    max_value=120,
    value=40,
    step=1
)

st.subheader("Laboratory Measurements")

age = st.number_input(
    "Age (Years)",
    min_value=18,
    max_value=120,
    value=40
)

urea = st.number_input(
    "Urea (mmol/L)",
    min_value=0.5,
    max_value=40.0,
    value=4.6,
    step=0.1,
    help="Typical healthy range: 2.5 - 7.5 mmol/L"
)

cr = st.number_input(
    "Creatinine (µmol/L)",
    min_value=5.0,
    max_value=800.0,
    value=60.0,
    step=1.0,
    help="Male: 62-115 µmol/L, Female: 44-97 µmol/L"
)

hba1c = st.number_input(
    "HbA1c (%)",
    min_value=3.0,
    max_value=20.0,
    value=5.5,
    step=0.1,
    help="Normal <5.7%, Prediabetes 5.7-6.4%, Diabetes ≥6.5%"
)

chol = st.number_input(
    "Total Cholesterol (mmol/L)",
    min_value=0.0,
    max_value=12.0,
    value=4.8,
    step=0.1,
    help="Normal: <5.2 mmol/L"
)

tg = st.number_input(
    "Triglycerides (mmol/L)",
    min_value=0.0,
    max_value=15.0,
    value=2.0,
    step=0.1,
    help="Normal: <1.7 mmol/L"
)

hdl = st.number_input(
    "HDL (mmol/L)",
    min_value=0.1,
    max_value=10.0,
    value=1.1,
    step=0.1,
    help="Higher values are generally protective"
)

ldl = st.number_input(
    "LDL (mmol/L)",
    min_value=0.1,
    max_value=10.0,
    value=2.5,
    step=0.1,
    help="Optimal: <2.6 mmol/L"
)

vldl = st.number_input(
    "VLDL (mmol/L)",
    min_value=0.1,
    max_value=35.0,
    value=0.9,
    step=0.1
)

st.subheader("Body Measurements")

bmi = st.number_input(
    "BMI (kg/m²)",
    min_value=10.0,
    max_value=60.0,
    value=25.0,
    step=0.1,
    help="Normal: 18.5-24.9 kg/m²"
)

if st.button("Predict Diabetes"):

    gender_encoded = 1 if gender == "Male" else 0

    features = [[
        gender_encoded,
        age,
        urea,
        cr,
        hba1c,
        chol,
        tg,
        hdl,
        ldl,
        vldl,
        bmi
    ]]

    # Scale input features
    features_scaled = scaler.transform(features)

    # Get prediction
    prediction = model.predict(features_scaled)[0]

    # Get probabilities for both classes
    probability = model.predict_proba(features_scaled)[0]

    # Match probabilities to class labels
    class_probs = dict(zip(model.classes_, probability))

    prob_diabetes = class_probs[1] * 100
    prob_no_diabetes = class_probs[0] * 100

    # Display prediction
    if prediction == 1:
        st.error("⚠️ High Risk of Diabetes")
        st.write(
            f"Model probability: {prob_diabetes:.2f}%"
        )
    else:
        st.success("✅ Low Risk of Diabetes")
        st.write(
            f"Model probability: {prob_no_diabetes:.2f}%"
        )


    st.info(
        "This is an ML-based prediction, not a medical diagnosis. "
        "Consult a healthcare professional for medical advice."
    )