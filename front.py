import streamlit as st
import requests
import pandas as pd

# -----------------------------------
# PAGE CONFIG
# -----------------------------------
st.set_page_config(
    page_title="Student ML Dashboard",
    page_icon="🎓",
    layout="wide"
)

BASE_URL = "http://127.0.0.1:8000"

# -----------------------------------
# SIDEBAR
# -----------------------------------
st.sidebar.title("🎯 Student ML System")

page = st.sidebar.selectbox(
    "Select Page",
    [
        "🏠 Home",
        "📊 Dataset Info",
        "🤖 Train Model",
        "🔮 Predict Student",
        "🧠 Student Analysis",
        "📈 Model Metrics"
    ]
)

# -----------------------------------
# HOME
# -----------------------------------
if page == "🏠 Home":

    st.title("🎓 Student Performance Prediction")

    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    col1.metric("Backend", "FastAPI")
    col2.metric("Frontend", "Streamlit")
    col3.metric("ML Model", "Random Forest")

    st.markdown("---")

    st.subheader("📌 Features")

    st.write("""
    ✅ FastAPI Backend  
    ✅ Streamlit Frontend  
    ✅ ML Prediction  
    ✅ Student Risk Analysis  
    ✅ Dataset Information  
    ✅ Model Training  
    ✅ Model Metrics  
    """)

# -----------------------------------
# DATASET INFO
# -----------------------------------
elif page == "📊 Dataset Info":

    st.title("📊 Dataset Information")

    if st.button("Load Dataset Info"):

        try:
            response = requests.get(f"{BASE_URL}/dataset/info")

            data = response.json()

            st.success("Dataset Loaded Successfully")

            st.write("### Rows")
            st.write(data["rows"])

            st.write("### Columns")
            st.write(data["columns"])

            st.write("### Column Names")
            st.write(data["column_names"])

        except:
            st.error("Backend Not Running!")

# -----------------------------------
# TRAIN MODEL
# -----------------------------------
elif page == "🤖 Train Model":

    st.title("🤖 Train ML Model")

    target = st.selectbox("Select Target", ["G3"])

    test_size = st.slider(
        "Test Size",
        0.1,
        0.5,
        0.2
    )

    task = st.selectbox(
        "Task Type",
        ["regression", "classification"]
    )

    if st.button("Train Model"):

        payload = {
            "target": target,
            "test_size": test_size,
            "random_state": 42,
            "task": task
        }

        try:
            response = requests.post(
                f"{BASE_URL}/model/train",
                json=payload
            )

            result = response.json()

            st.success("Model Trained Successfully ✅")

            st.json(result)

        except:
            st.error("Backend Server Not Running!")

# -----------------------------------
# PREDICT STUDENT
# -----------------------------------
elif page == "🔮 Predict Student":

    st.title("🔮 Student Prediction")

    col1, col2 = st.columns(2)

    with col1:

        age = st.slider("Age", 10, 25, 16)

        studytime = st.slider("Study Time", 1, 4, 2)

        failures = st.slider("Failures", 0, 4, 0)

        absences = st.slider("Absences", 0, 50, 4)

    with col2:

        G1 = st.slider("G1 Grade", 0, 20, 10)

        G2 = st.slider("G2 Grade", 0, 20, 10)

        internet = st.selectbox(
            "Internet",
            ["yes", "no"]
        )

        higher = st.selectbox(
            "Higher Education",
            ["yes", "no"]
        )

    if st.button("Predict"):

        payload = {
            "school": "GP",
            "sex": "F",
            "age": age,
            "address": "U",
            "famsize": "GT3",
            "Pstatus": "T",
            "Medu": 2,
            "Fedu": 2,
            "Mjob": "other",
            "Fjob": "other",
            "reason": "course",
            "guardian": "mother",
            "traveltime": 1,
            "studytime": studytime,
            "failures": failures,
            "schoolsup": "no",
            "famsup": "yes",
            "paid": "no",
            "activities": "yes",
            "nursery": "yes",
            "higher": higher,
            "internet": internet,
            "romantic": "no",
            "famrel": 4,
            "freetime": 3,
            "goout": 3,
            "Dalc": 1,
            "Walc": 1,
            "health": 3,
            "absences": absences,
            "G1": G1,
            "G2": G2
        }

        try:

            response = requests.post(
                f"{BASE_URL}/predict",
                json=payload
            )

            result = response.json()

            st.success("Prediction Completed ✅")

            st.metric(
                "Predicted G3",
                result["predicted_G3"]
            )

            st.write("### Status")
            st.success(result["status"])

        except:
            st.error("Backend Server Not Running!")

# -----------------------------------
# STUDENT ANALYSIS
# -----------------------------------
elif page == "🧠 Student Analysis":

    st.title("🧠 Student Risk Analysis")

    failures = st.slider(
        "Failures",
        0,
        4,
        0
    )

    studytime = st.slider(
        "Study Time",
        1,
        4,
        2
    )

    absences = st.slider(
        "Absences",
        0,
        50,
        4
    )

    G1 = st.slider(
        "G1",
        0,
        20,
        10
    )

    G2 = st.slider(
        "G2",
        0,
        20,
        10
    )

    internet = st.selectbox(
        "Internet Access",
        ["yes", "no"]
    )

    if st.button("Analyze Student"):

        payload = {
            "school": "GP",
            "sex": "F",
            "age": 16,
            "address": "U",
            "famsize": "GT3",
            "Pstatus": "T",
            "Medu": 2,
            "Fedu": 2,
            "Mjob": "other",
            "Fjob": "other",
            "reason": "course",
            "guardian": "mother",
            "traveltime": 1,
            "studytime": studytime,
            "failures": failures,
            "schoolsup": "no",
            "famsup": "yes",
            "paid": "no",
            "activities": "yes",
            "nursery": "yes",
            "higher": "yes",
            "internet": internet,
            "romantic": "no",
            "famrel": 4,
            "freetime": 3,
            "goout": 3,
            "Dalc": 1,
            "Walc": 1,
            "health": 3,
            "absences": absences,
            "G1": G1,
            "G2": G2
        }

        try:

            response = requests.post(
                f"{BASE_URL}/student/analyze",
                json=payload
            )

            result = response.json()

            st.success("Analysis Completed")

            st.write("### Risk Level")
            st.warning(result["risk_level"])

            st.write("### Reasons")
            st.write(result["reasons"])

            st.write("### Suggestion")
            st.info(result["suggestion"])

        except:
            st.error("Backend Not Running!")

# -----------------------------------
# MODEL METRICS
# -----------------------------------
elif page == "📈 Model Metrics":

    st.title("📈 Model Metrics")

    if st.button("Load Metrics"):

        try:

            response = requests.get(
                f"{BASE_URL}/model/metrics"
            )

            result = response.json()

            st.success("Metrics Loaded")

            st.json(result)

        except:
            st.error("Backend Server Not Running!")