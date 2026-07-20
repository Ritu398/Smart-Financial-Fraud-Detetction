import joblib
import pandas as pd

# Load model
model = joblib.load("models/fraud_model.pkl")

# Load dataset
df = pd.read_csv("dataset/creditcard.csv")

# First 10 transactions
X = df.drop("Class", axis=1).iloc[:10]
y = df["Class"].iloc[:10]

# Predict
predictions = model.predict(X)

for i in range(len(X)):
    actual = "Fraud" if y.iloc[i] == 1 else "Genuine"
    predicted = "Fraud" if predictions[i] == 1 else "Genuine"

    print(f"Transaction {i+1}")
    print(f"Actual    : {actual}")
    print(f"Predicted : {predicted}")
    print("-" * 30)