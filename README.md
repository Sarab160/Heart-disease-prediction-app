# 💓 Heart Disease Prediction App using Logistic Regression

This project is a **machine learning web application** built with **Streamlit** that predicts the likelihood of heart disease in a patient based on various medical parameters. The model is trained using **Logistic Regression** with **Polynomial Features** and **OneHotEncoded categorical data**.

---

## 📌 Demo

👉https://heart-disease-prediction-app-ptobepowsny65wnewrdzmn.streamlit.app/

---

## 🧠 Problem Statement

Heart disease is one of the leading causes of death globally. Early diagnosis can significantly reduce the risk. This model predicts the presence (1) or absence (0) of heart disease in a patient using clinical features.

---

## 🗂️ Dataset

- Source: [heart.csv](./heart.csv)
- Features:
  - **Numerical:** `Age`, `RestingBP`, `Cholesterol`, `FastingBS`, `MaxHR`, `Oldpeak`
  - **Categorical:** `Sex`, `ChestPainType`, `RestingECG`, `ExerciseAngina`, `ST_Slope`
  - **Target:** `HeartDisease` (0 = No, 1 = Yes)

---

## 🛠️ Tech Stack

- Python
- Streamlit (Web App UI)
- Pandas, Seaborn, Matplotlib (Data Analysis & Visualization)
- Scikit-learn (Logistic Regression, Preprocessing, Evaluation)

---

## ⚙️ Model Pipeline

1. **Data Cleaning** – Removed missing and inconsistent entries.
2. **Feature Engineering**:
   - One-Hot Encoding for categorical features (drop first to avoid dummy variable trap).
   - Polynomial Features for capturing non-linear relationships.
3. **Model** – Logistic Regression trained on transformed features.
4. **Evaluation Metrics**:
   - Accuracy
   - Precision
   - Recall
   - F1 Score
   - Confusion Matrix (visualized)

---

## 🧪 Model Performance

| Metric     | Value |
|------------|-------|
| Accuracy   | ~0.85 |
| Precision  | ~0.88 |
| Recall     | ~0.87 |
| F1 Score   | ~0.87 |

*(Exact values depend on train-test split)*

---
