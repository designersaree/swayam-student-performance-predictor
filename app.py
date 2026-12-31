import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Swayam AI",
    page_icon="🎓",
    layout="wide"
)

@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

model = load_model()

st.title("SWAYAM AI")
st.subheader("Student Performance Predictor")

st.info(
    "Educational ML prototype trained on synthetic data."
)

st.sidebar.header("Student Information")

hours = st.sidebar.slider(
    "Daily Study Hours", 1.0, 10.0, 5.0
)

attendance = st.sidebar.slider(
    "Attendance (%)", 50, 100, 80
)

previous = st.sidebar.slider(
    "Previous Exam Marks", 30, 95, 60
)

mock = st.sidebar.slider(
    "Mock Test Marks", 25, 95, 70
)

input_data = pd.DataFrame({
    "Study_Hours": [hours],
    "Attendance": [attendance],
    "Previous_Marks": [previous],
    "Mock_Test_Marks": [mock]
})

if st.sidebar.button("Predict Marks"):

    prediction = model.predict(input_data)[0]

    prediction = max(0, min(100, prediction))

    col1, col2 = st.columns(2)

    col1.metric(
        "Predicted Final Marks",
        f"{prediction:.2f}/100"
    )

    col2.metric(
        "Mock Test Marks",
        mock
    )

    st.progress(float(prediction / 100))

    st.caption(
        "This estimate is for demonstration, "
        "not an actual examination result."
    )

st.divider()

st.subheader("Model Performance Comparison")

results = pd.read_csv("model_comparison.csv")

st.dataframe(results, use_container_width=True)

st.bar_chart(
    results.set_index("Model")["R2 Score"]
)