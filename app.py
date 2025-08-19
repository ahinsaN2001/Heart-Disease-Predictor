import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px

# Load data
df = pd.read_csv("data/heart.csv")

# Load scaler
scaler = pickle.load(open("model/scaler.pkl", "rb"))

# Sidebar - Model selection
model_choice = st.sidebar.selectbox(
    "Select Model", 
    ["Random Forest", "Logistic Regression"]
)

# Load chosen model
if model_choice == "Random Forest":
    model = pickle.load(open("model/model_rf.pkl", "rb"))
else:
    model = pickle.load(open("model/model_lr.pkl", "rb"))

# Page config
st.set_page_config(page_title="Heart Disease Prediction", layout="wide")

# Sidebar navigation
menu = st.sidebar.radio(
    "Navigation", 
    ["Dataset Overview", "Visualizations", "Prediction", "Model Performance"]
)

# Dataset Overview
if menu == "Dataset Overview":
    st.title("Heart Disease Dataset Overview")
    st.write("Shape of dataset:", df.shape)
    st.dataframe(df.head())
    st.write("Column types:")
    st.write(df.dtypes)

# Visualizations
elif menu == "Visualizations":
    st.title("Visualizations")
    fig_corr = px.imshow(df.corr(), text_auto=True, aspect="auto", title="Correlation Heatmap")
    st.plotly_chart(fig_corr)

    fig_scatter = px.scatter(
        df, x="age", y="chol", color=df["target"].astype(str),
        labels={"target": "Heart Disease"}
    )
    st.plotly_chart(fig_scatter)

    fig_box = px.box(
        df, x="target", y="thalach", points="all", color=df["target"].astype(str)
    )
    st.plotly_chart(fig_box)

# Prediction
elif menu == "Prediction":
    st.title(f"Predict Heart Disease Risk ({model_choice})")

    # Inputs
    age = st.slider("Age", 20, 80, 50)
    sex = st.selectbox("Sex", [0, 1], format_func=lambda x: "Female" if x == 0 else "Male")
    cp = st.selectbox("Chest Pain Type (cp)", [0, 1, 2, 3])
    trestbps = st.slider("Resting BP (trestbps)", 80, 200, 120)
    chol = st.slider("Cholesterol (chol)", 100, 600, 200)
    fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1])
    restecg = st.selectbox("Rest ECG (restecg)", [0, 1, 2])
    thalach = st.slider("Max Heart Rate (thalach)", 70, 210, 150)
    exang = st.selectbox("Exercise-induced Angina", [0, 1])
    oldpeak = st.slider("Oldpeak", 0.0, 6.0, 1.0, step=0.1)
    slope = st.selectbox("Slope", [0, 1, 2])
    ca = st.selectbox("Number of Major Vessels (ca)", [0, 1, 2, 3, 4])
    thal = st.selectbox("Thal", [0, 1, 2, 3])

    # Create input array
    input_data = np.array([[age, sex, cp, trestbps, chol, fbs, restecg,
                            thalach, exang, oldpeak, slope, ca, thal]])

    # Scale input
    input_scaled = scaler.transform(input_data)

    if st.button("Predict"):
        prediction = model.predict(input_scaled)[0]
        proba = model.predict_proba(input_scaled)[0][1]
        st.write("Prediction:", "Heart Disease" if prediction == 1 else "No Heart Disease")
        st.write(f"Risk Probability: {proba:.2f}")

# Model Performance
elif menu == "Model Performance":
    st.title("Model Performance")
    st.write("You can show your metrics, confusion matrix, and model comparison here.")
