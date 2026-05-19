import streamlit as st    
import pandas as pd
import joblib

model = joblib.load('best_model_regression_logistique.pkl')
scaler = joblib.load('scaler.pkl')

st.title('Heart Disease Prediction')

age = st.number_input('Age', 20, 100, 54)
sex = st.selectbox('Sex', [0, 1])
cp = st.selectbox('Chest Pain Type (cp)', [0, 1, 2, 3])
trestbps = st.number_input('Resting BP (trestbps)', 80, 220, 130)
chol = st.number_input('Cholesterol (chol)', 100, 600, 240)
fbs = st.selectbox('Fasting Blood Sugar > 120 (fbs)', [0, 1])
restecg = st.selectbox('Resting ECG (restecg)', [0, 1, 2])
thalach = st.number_input('Max Heart Rate (thalach)', 60, 220, 150)
exang = st.selectbox('Exercise Angina (exang)', [0, 1])
oldpeak = st.number_input('Oldpeak', 0.0, 7.0, 1.0, 0.1)
slope = st.selectbox('Slope', [0, 1, 2])
ca = st.selectbox('CA', [0, 1, 2, 3, 4])
thal = st.selectbox('Thal', [0, 1, 2, 3])

if st.button('Predict'):
    data = pd.DataFrame([{
        'age': age,
        'sex': sex,
        'cp': cp,
        'trestbps': trestbps,
        'chol': chol,
        'fbs': fbs,
        'restecg': restecg,
        'thalach': thalach,
        'exang': exang,
        'oldpeak': oldpeak,
        'slope': slope,
        'ca': ca,
        'thal': thal
    }])

    data_scaled = scaler.transform(data)

    pred = model.predict(data_scaled)[0]
    proba = model.predict_proba(data_scaled)[0][1]

    label = 'Heart Disease' if pred == 1 else 'No Heart Disease'

    st.subheader(f'Prediction: {label}')
    st.write(f'Probability of disease: {proba:.2%}')