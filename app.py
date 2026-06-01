import streamlit as st
import numpy as np
import joblib

st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon="🩺",
    layout="centered"
)

st.markdown("""
    <style>
    .main {
        background-color: #f5f7fa;
    }

    .stButton>button {
        width: 100%;
        background-color: #1f77b4;
        color: white;
        border-radius: 10px;
        height: 50px;
        font-size: 18px;
        font-weight: bold;
    }

    .stButton>button:hover {
        background-color: #1565c0;
    }

    h1 {
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)

# Load model and scaler
model = joblib.load('model/disease_model.pkl')
scaler = joblib.load('model/scaler.pkl')

st.title("🩺 Diabetes Prediction System")

st.markdown("""
### AI Powered Health Risk Assessment

Enter the patient's medical details below and get an instant diabetes risk prediction.
""")

# User Inputs
with st.expander("📋 Patient Details", expanded=True):

    pregnancies = st.number_input("Pregnancies", 0, 20, 1)

    glucose = st.number_input("Glucose Level", 0, 300, 120)

    blood_pressure = st.number_input("Blood Pressure", 0, 200, 70)

    skin_thickness = st.number_input("Skin Thickness", 0, 100, 20)

    insulin = st.number_input("Insulin Level", 0, 900, 80)

    bmi = st.number_input("BMI", 0.0, 70.0, 25.0)

    dpf = st.number_input(
        "Diabetes Pedigree Function",
        0.0,
        3.0,
        0.5
    )

    age = st.number_input("Age", 1, 120, 25)

if st.button("Predict Diabetes"):

    input_data = np.array([
        pregnancies,
        glucose,
        blood_pressure,
        skin_thickness,
        insulin,
        bmi,
        dpf,
        age
    ]).reshape(1, -1)

    # Scale input
    input_data = scaler.transform(input_data)

    # Prediction
    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)

    risk = probability[0][1] * 100

    st.metric(
        label="Diabetes Risk",
        value=f"{risk:.1f}%"
    )

    if prediction[0] == 1:
        st.error("⚠️ High Risk of Diabetes")
    else:
        st.success("✅ Low Risk of Diabetes")