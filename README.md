# 💳 AI Financial Fraud Detection System

## 📖 Project Overview

The **AI Financial Fraud Detection System** is a Machine Learning-based web application developed to detect fraudulent credit card transactions. The project uses the **Random Forest Classifier** algorithm trained on the **Credit Card Fraud Detection** dataset from Kaggle.

A user-friendly **Streamlit** web application was developed to allow users to test sample transactions and classify them as **Genuine** or **Fraudulent**, along with the prediction confidence.

---

# 🎯 Problem Statement

With the rapid growth of digital payments and online banking, credit card fraud has become a major concern for financial institutions. Traditional fraud detection methods are often time-consuming and may fail to detect suspicious transactions in real time.

This project demonstrates how Machine Learning can assist in identifying fraudulent transactions efficiently.

---

# 🎯 Objectives

- Develop a Machine Learning model to detect fraudulent transactions.
- Build an interactive Streamlit web application.
- Evaluate model performance using standard classification metrics.
- Demonstrate the practical use of AI in financial fraud detection.

---

# 🛠️ Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Joblib


---

## 📊 Dataset

The project uses the **Credit Card Fraud Detection Dataset** from Kaggle.

Dataset Link:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

> **Note:** The dataset is not included in this repository due to its size. Download it from Kaggle and place `creditcard.csv` inside the `dataset/` folder before running the application.

### Dataset Statistics

| Total Transactions : 284,807 
| Genuine Transactions : 284,315
| Fraud Transactions : 492
| Features : 30
| Target Column : Class

```
Class = 0 → Genuine Transaction
Class = 1 → Fraud Transaction
```

---

# 📈 Dataset Analysis

The dataset was analyzed to understand the distribution of genuine and fraudulent transactions before model training.

![Class Distribution](screenshots/class_distribution.png)

### Observation

- Genuine Transactions: **284,315**
- Fraud Transactions: **492**
- The dataset is highly imbalanced, making fraud detection a challenging classification problem.

---

# 🏗️ Project Development Process

### Step 1 – Dataset Collection

The dataset was downloaded from Kaggle and imported into Python using Pandas.

### Step 2 – Data Analysis

The dataset was analyzed to understand the transaction distribution and identify class imbalance.

### Step 3 – Data Preprocessing

The following preprocessing steps were performed:

- Dataset loading
- Missing value check
- Feature selection
- Train-test split

### Step 4 – Model Training

A **Random Forest Classifier** was trained using the processed dataset.

### Step 5 – Model Evaluation

The model was evaluated using:

- Accuracy Score
- Classification Report
- Confusion Matrix

### Model Output

![Model Output](screenshots/model_output.png)

### Step 6 – Model Saving

The trained model was saved using Joblib for later use in the web application.

```python
joblib.dump(model, "models/fraud_model.pkl")
```

### Step 7 – Streamlit Web Application

The trained model was integrated into a Streamlit web application for real-time fraud prediction.

### Streamlit Application Code

![Application Code](screenshots/app_code.png)

---

# 🔄 System Workflow

```text
Credit Card Dataset
        │
        ▼
Data Preprocessing
        │
        ▼
Exploratory Data Analysis
        │
        ▼
Random Forest Model Training
        │
        ▼
Model Evaluation
        │
        ▼
Model Saved (.pkl)
        │
        ▼
Streamlit Web Application
        │
        ▼
Fraud Prediction
```

---

# 📂 Project Structure

![Project Structure](screenshots/project_structure.png)

---

# 📸 Application Screenshots

## 🏠 Home Page

![Home](screenshots/home.png)

---

## 🚨 Fraud Transaction Prediction

![Fraud Prediction](screenshots/fraud_prediction.png)

---

## ✅ Genuine Transaction Prediction

![Genuine Prediction](screenshots/genuine_prediction.png)

---

# ✨ Features

- Machine Learning-based Fraud Detection
- Streamlit Web Application
- Fraud & Genuine Transaction Prediction
- Prediction Confidence
- Interactive User Interface

---

# 🚀 Installation

```bash
git clone https://github.com/RameezAkh/AI_Financial_Fraud_Detection.git

cd AI_Financial_Fraud_Detection

pip install -r requirements.txt

python -m streamlit run app.py
```

---


# 👨‍💻 Developer

**Ritu Bhati**

Project: **AI Financial Fraud Detection System**