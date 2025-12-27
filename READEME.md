# Customer Churn Prediction App

📉 **Customer Churn Prediction** is a web application built with **Streamlit** that predicts whether a bank customer is likely to leave (churn) using an **Artificial Neural Network (ANN)** trained with **TensorFlow**.

---

## About

This application allows users to input customer details and instantly get a **probabilistic prediction** of whether the customer is likely to churn. It is designed for banks and financial institutions to help identify at-risk customers and take preventive actions.

The model was trained on a customer dataset with 11 key features and implements a simple yet effective ANN architecture. All categorical features are dummy encoded, and numeric features are scaled for better performance.

---

## Features

- Predict churn probability based on customer features:
  - Credit Score
  - Geography
  - Gender
  - Age
  - Tenure
  - Balance
  - Number of Products
  - Credit Card ownership
  - Active Member status
  - Estimated Salary
- Probabilistic prediction (0–1) with visual feedback:
  - Progress bar
  - Conditional success/error message with emojis
- Clean and interactive UI with sidebar description
- ANN model architecture:
  - Input layer: 11 neurons
  - Hidden layers: 11, 7, 6 neurons
  - Output layer: 1 neuron with sigmoid activation
- Scaled input features using `StandardScaler`
- Dummy encoding for categorical features (Geography & Gender)
- Expandable sidebar sections explaining the project and model

---

## Prediction Screenshot

Here is an example of the prediction output:
![Demo Screenshot](image/img1.png)

![Prediction Screenshot](image/img2.png)



## Live Demo

🚀 Deployed Application:  
👉 [https://customer-churn-prediction18.streamlit.app](https://customer-churn-prediction18.streamlit.app/)


