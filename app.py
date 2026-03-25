import streamlit as st
import numpy as np
import pickle

# Load model
model = pickle.load(open('model.pkl', 'rb'))

st.title(" Heart Disease Prediction")

# Inputs
age = st.slider("Age", 20, 80)
sex = st.selectbox("Sex (0=Female, 1=Male)", [0,1])
cp = st.selectbox("Chest Pain Type", [0,1,2,3])
trestbps = st.slider("Resting BP", 80, 200)
chol = st.slider("Cholesterol", 100, 400)
fbs = st.selectbox("Fasting Blood Sugar", [0,1])
restecg = st.selectbox("Rest ECG", [0,1,2])
thalach = st.slider("Max Heart Rate", 70, 210)
exang = st.selectbox("Exercise Angina", [0,1])
oldpeak = st.slider("Oldpeak", 0.0, 6.0)
slope = st.selectbox("Slope", [0,1,2])
ca = st.selectbox("CA", [0,1,2,3])
thal = st.selectbox("Thal", [0,1,2])

# Prediction
if st.button(" Predict"):
    data = np.array([[age, sex, cp, trestbps, chol, fbs,
                      restecg, thalach, exang, oldpeak,
                      slope, ca, thal]])

    prediction = model.predict(data)[0]
    prob = model.predict_proba(data)[0][1]

    if prediction == 1:
        st.error(" Heart Disease Detected")
    else:
        st.success(" No Heart Disease")

    st.write(f"Risk Score: {prob:.2f}")
    