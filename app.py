
import streamlit as st
import numpy as np
import joblib

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Diabetes Risk Assessment",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #f6f9fc;
    color: #19324d;
}

/* Main content width */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #ffffff;
    border-right: 1px solid #e4edf5;
}

/* Headings */
h1, h2, h3 {
    color: #173b61 !important;
}

/* Input labels */
label {
    color: #344e68 !important;
    font-weight: 600 !important;
}

/* Input fields */
div[data-baseweb="input"] {
    background-color: white;
    border-radius: 9px;
}

div[data-baseweb="input"] input {
    color: #19324d !important;
}

/* Buttons */
.stButton > button,
.stFormSubmitButton > button {
    width: 100%;
    background-color: #2478c8;
    color: white;
    border: none;
    border-radius: 10px;
    height: 48px;
    font-size: 16px;
    font-weight: 600;
    transition: 0.2s;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background-color: #155da0;
    color: white;
    border: none;
}

/* Cards */
.info-card {
    background: white;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #e3edf6;
    margin-bottom: 18px;
}

.result-card {
    background: white;
    padding: 25px;
    border-radius: 16px;
    border: 1px solid #dce8f3;
    margin-top: 20px;
}

/* Hero section */
.hero {
    background: linear-gradient(120deg, #e8f3ff, #f5faff);
    padding: 30px;
    border-radius: 18px;
    border: 1px solid #dceafb;
    margin-bottom: 25px;
}

.hero-title {
    font-size: 34px;
    font-weight: 750;
    color: #173b61;
    margin-bottom: 8px;
}

.hero-subtitle {
    font-size: 16px;
    color: #55718d;
}

/* Small text */
.small-text {
    color: #71869b;
    font-size: 13px;
}

/* Divider */
hr {
    border-color: #e4edf5;
}

/* Prediction metric visibility */
div[data-testid="stMetric"] {
    background-color: #ffffff;
    border: 1px solid #dce8f3;
    padding: 20px;
    border-radius: 14px;
}

div[data-testid="stMetricLabel"] {
    color: #526b83 !important;
}

div[data-testid="stMetricValue"] {
    color: #173b61 !important;
    font-weight: 750 !important;
}

/* Progress bar */
div[data-testid="stProgress"] {
    margin-top: 15px;
    margin-bottom: 20px;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# LOAD TRAINED MODEL AND SCALER
# --------------------------------------------------

@st.cache_resource
def load_artifacts():
    model = joblib.load("model/disease_model.pkl")
    scaler = joblib.load("model/scaler.pkl")
    return model, scaler


try:
    model, scaler = load_artifacts()

except Exception as e:
    st.error("Unable to load the trained model or scaler.")
    st.code(str(e))
    st.info(
        "Check that disease_model.pkl and scaler.pkl "
        "are present inside the model folder."
    )
    st.stop()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown("""
<div style="padding: 10px 0 20px 0;">

<h2 style="color:#173b61;">SugarSense</h2>

<p style="color:#526b83; font-size:14px;">
Diabetes Risk Assessment
</p>

<hr style="border-color:#dce8f3;">

<h3 style="color:#173b61; margin-top:35px;">
Navigation
</h3>

<div style="color:#344e68; line-height:3;">
🏠 &nbsp; Risk Assessment<br>
📊 &nbsp; Prediction Results<br>
ℹ️ &nbsp; About the Project
</div>

<hr style="border-color:#dce8f3; margin-top:25px;">

<h3 style="color:#173b61;">About</h3>

<p style="color:#526b83; line-height:1.8;">
An educational machine learning application
that estimates diabetes risk using patient
health parameters.
</p>

<hr style="border-color:#dce8f3;">

<p style="color:#526b83; font-size:12px;">
Powered by Python & Machine Learning
</p>

</div>
""", unsafe_allow_html=True)

# --------------------------------------------------
# HERO SECTION
# --------------------------------------------------

st.markdown("""
<div class="hero">
<div class="hero-title">Diabetes Risk Assessment</div>
<div class="hero-subtitle">
AI-assisted health risk estimation using machine learning.
Enter the required health information to generate a prediction.
</div>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# PATIENT INPUT FORM
# --------------------------------------------------

st.markdown("## Patient Assessment")

st.write(
    "Enter the patient's health parameters below."
)

st.markdown(
    '<div class="info-card">',
    unsafe_allow_html=True
)

with st.form("diabetes_prediction_form"):

    st.markdown("### 👤 Patient Information")

    col1, col2 = st.columns(2)

    with col1:
        pregnancies = st.number_input(
            "Number of Pregnancies",
            min_value=0,
            max_value=20,
            value=1,
            help="Number of times pregnant."
        )

        glucose = st.number_input(
            "Glucose Level (mg/dL)",
            min_value=0,
            max_value=300,
            value=120
        )

        blood_pressure = st.number_input(
            "Blood Pressure (mm Hg)",
            min_value=0,
            max_value=200,
            value=70
        )

        skin_thickness = st.number_input(
            "Skin Thickness (mm)",
            min_value=0,
            max_value=100,
            value=20
        )

    with col2:
        insulin = st.number_input(
            "Insulin Level (mu U/ml)",
            min_value=0,
            max_value=900,
            value=80
        )

        bmi = st.number_input(
            "BMI",
            min_value=0.0,
            max_value=70.0,
            value=25.0,
            step=0.1,
            format="%.1f"
        )

        dpf = st.number_input(
            "Diabetes Pedigree Function",
            min_value=0.0,
            max_value=3.0,
            value=0.5,
            step=0.01,
            format="%.2f"
        )

        age = st.number_input(
            "Age (years)",
            min_value=1,
            max_value=120,
            value=25
        )

    st.divider()

    submitted = st.form_submit_button(
        "Generate Diabetes Risk Assessment"
    )

st.markdown("</div>", unsafe_allow_html=True)

# --------------------------------------------------
# PREDICTION HISTORY INITIALIZATION
# --------------------------------------------------

if "history" not in st.session_state:
    st.session_state["history"] = []

# --------------------------------------------------
# PREDICTION LOGIC
# --------------------------------------------------

if submitted:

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

    try:

        # Apply the original trained scaler
        scaled_data = scaler.transform(input_data)

        # Predict class
        prediction = model.predict(scaled_data)

        # Get probability for class 1
        probabilities = model.predict_proba(scaled_data)

        class_index = list(model.classes_).index(1)

        risk = float(
            probabilities[0][class_index] * 100
        )

        # Save result in session state
        st.session_state["prediction"] = int(prediction[0])
        st.session_state["risk"] = risk
        st.session_state["history"].append({
    "Prediction": "Positive" if prediction[0] == 1 else "Negative",
    "Model Probability": f"{risk:.1f}%"
})

    except Exception as e:

        st.error("Prediction could not be generated.")
        st.code(str(e))

# --------------------------------------------------
# RESULTS SECTION
# --------------------------------------------------

if "prediction" in st.session_state:

    prediction = st.session_state["prediction"]
    risk = st.session_state["risk"]

    st.divider()

    st.markdown("## 📊 Assessment Results")

    st.write(
        "The model has processed the submitted health parameters."
    )

    st.markdown(
        '<div class="result-card">',
        unsafe_allow_html=True
    )

    result_col1, result_col2 = st.columns(2)

    with result_col1:

        st.metric(
            label="Estimated Model Probability",
            value=f"{risk:.1f}%"
        )

    with result_col2:

        st.metric(
            label="Model Classification",
            value="Positive" if prediction == 1 else "Negative"
        )

    st.progress(
        min(max(int(round(risk)), 0), 100)
    )

    if prediction == 1:

        st.error(
            "⚠️ The model classified this assessment "
            "as positive for diabetes."
        )

        st.write(
            "The model's predicted probability for "
            f"class 1 is {risk:.1f}%."
        )

    else:

        st.success(
            "✅ The model classified this assessment "
            "as negative for diabetes."
        )

        st.write(
            "The model's predicted probability for "
            f"class 1 is {risk:.1f}%."
        )

    st.markdown("</div>", unsafe_allow_html=True)

    st.caption(
        "The percentage represents the model's estimated "
        "class probability, not a clinically validated "
        "individual risk score."
    )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

with st.container():

    st.markdown(
        "<h3 style='text-align:center; color:#173b61;'>"
        "🩺 SugarSense"
        "</h3>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<p style='text-align:center; color:#526b83;'>"
        "AI-Powered Diabetes Risk Assessment"
        "</p>",
        unsafe_allow_html=True
    )

    st.caption(
        "An educational machine learning project. "
        "Not a medical diagnostic tool."
    )

    st.caption(
        "© 2026 SugarSense | Built with Python and Streamlit"
    )

    # --------------------------------------------------
# PREDICTION HISTORY DASHBOARD
# --------------------------------------------------

st.divider()

st.markdown("## 📊 Prediction History")

st.write(
    "Overview of predictions generated during this session."
)

if st.session_state["history"]:

    st.metric(
        "Total Predictions",
        len(st.session_state["history"])
    )

    st.dataframe(
        st.session_state["history"],
        use_container_width=True,
        hide_index=True
    )
        # Prediction Probability Chart
    st.markdown("### 📈 Prediction Probability Trend")

    probabilities = [
        float(item["Model Probability"].replace("%", ""))
        for item in st.session_state["history"]
    ]

    st.line_chart(probabilities)

else:
    st.info("No predictions generated yet.")