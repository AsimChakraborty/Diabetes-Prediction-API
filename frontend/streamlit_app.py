import os
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Diabetes Prediction", page_icon="🩺", layout="centered")
st.title("🩺 Diabetes Prediction")

with st.sidebar:
    st.subheader("API")
    st.write(f"API URL: `{API_URL}`")
    if st.button("Check /health"):
        try:
            r = requests.get(f"{API_URL}/health", timeout=10)
            st.success(r.json())
        except Exception as e:
            st.error(str(e))
    if st.button("Show /metrics"):
        try:
            r = requests.get(f"{API_URL}/metrics", timeout=10)
            st.json(r.json())
        except Exception as e:
            st.error(str(e))

st.markdown("Enter patient values and click **Predict**:")

with st.form("predict_form"):
    c1, c2 = st.columns(2)
    with c1:
        Pregnancies = st.number_input("Pregnancies", min_value=0.0, value=2.0, step=1.0)
        Glucose = st.number_input("Glucose", min_value=0.0, value=120.0)
        BloodPressure = st.number_input("BloodPressure", min_value=0.0, value=70.0)
        SkinThickness = st.number_input("SkinThickness", min_value=0.0, value=20.0)
    with c2:
        Insulin = st.number_input("Insulin", min_value=0.0, value=80.0)
        BMI = st.number_input("BMI", min_value=0.0, value=30.0, format="%.1f")
        DiabetesPedigreeFunction = st.number_input("DiabetesPedigreeFunction", min_value=0.0, value=0.35, format="%.3f")
        Age = st.number_input("Age", min_value=0.0, value=33.0, step=1.0)

    submitted = st.form_submit_button("Predict")

if submitted:
    payload = {
        "Pregnancies": Pregnancies,
        "Glucose": Glucose,
        "BloodPressure": BloodPressure,
        "SkinThickness": SkinThickness,
        "Insulin": Insulin,
        "BMI": BMI,
        "DiabetesPedigreeFunction": DiabetesPedigreeFunction,
        "Age": Age,
    }
    try:
        r = requests.post(f"{API_URL}/predict", json=payload, timeout=30)
        if r.status_code == 200:
            data = r.json()
            label = "✅ Not Diabetic" if data["prediction"] == 0 else "⚠️ Diabetic"
            st.subheader("Result")
            st.write(label)
            st.write(f"Confidence: **{data['confidence']:.2f}**")
        else:
            st.error(f"API error: {r.status_code} - {r.text}")
    except Exception as e:
        st.error(str(e))
