import streamlit as st
import numpy as np
import joblib
from tensorflow.keras.models import load_model

# -------------------------
# Page Config
# -------------------------
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📉",
    layout="centered"
)

# -------------------------
# Sidebar Info
# -------------------------
st.sidebar.title("About Project")

with st.sidebar.expander("Project Overview"):
    st.write("""
    **Customer Churn Prediction**
    
    Predicts whether a bank customer is likely to leave (churn) using an ANN model trained with TensorFlow.
    """)

with st.sidebar.expander("How ANN Works"):
    st.write("""
    - Input features: credit score, age, balance, tenure, geography, gender, and account info
    - Categorical features (Geography & Gender) are encoded numerically
    - Features scaled with StandardScaler
    - ANN:
      - Input layer: 11 neurons
      - Hidden layers: 11, 7, 6 neurons
      - Output: 1 neuron, sigmoid activation
    - Model outputs probability (0–1)
    - Probabilistic prediction for guidance only
    """)

# -------------------------
# Load Model & Scaler
# -------------------------
@st.cache_resource
def load_resources():
    model = load_model("models/churn_model.keras")
    scaler = joblib.load("models/scaler.pkl")
    return model, scaler

model, scaler = load_resources()

# -------------------------
# UI
# -------------------------
st.title("📉 Customer Churn Prediction")
st.caption("ANN-based churn prediction using TensorFlow")

st.divider()

# -------------------------
# User Inputs (MATCH DATASET)
# -------------------------
credit_score = st.number_input("Credit Score", 300, 900, 650)
geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
gender = st.selectbox("Gender", ["Male", "Female"])
age = st.slider("Age", 18, 100, 35)
tenure = st.slider("Tenure (years)", 0, 10, 5)
balance = st.number_input("Balance", 0.0, 300000.0, 50000.0)
num_products = st.slider("Number of Products", 1, 4, 2)
has_cr_card = st.selectbox("Has Credit Card", [0, 1])
is_active = st.selectbox("Is Active Member", [0, 1])
estimated_salary = st.number_input("Estimated Salary", 0.0, 200000.0, 50000.0)

# -------------------------
# Dummy Encoding (SAME AS TRAINING)
# drop_first=True logic
# Geography: France dropped
geo_germany = 1 if geography == "Germany" else 0
geo_spain = 1 if geography == "Spain" else 0

# Gender: Female dropped
gender_male = 1 if gender == "Male" else 0

# -------------------------
# Prepare Input (ORDER MATTERS!)
# -------------------------
input_data = np.array([[ 
    credit_score,
    age,
    tenure,
    balance,
    num_products,
    has_cr_card,
    is_active,
    estimated_salary,
    geo_germany,
    geo_spain,
    gender_male
]])

# Scale input
input_scaled = scaler.transform(input_data)

# -------------------------
# Prediction
# -------------------------
if st.button("Predict Churn"):
    probability = model.predict(input_scaled)[0][0]

    st.divider()
    st.subheader("Prediction Result")

    st.progress(float(probability))

    if probability >= 0.5:
        st.error(f"🔥 High Risk of Churn — {probability*100:.2f}%")
    else:
        st.success(f"✅ Low Risk of Churn — {(1-probability)*100:.2f}%")

    st.caption("Note: Prediction is based on historical data patterns and intended for guidance only.")
