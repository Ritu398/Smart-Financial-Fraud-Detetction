import joblib
import pandas as pd

# Load the trained model
model = joblib.load("models/fraud_model.pkl")

# Load dataset
df = pd.read_csv("dataset/creditcard.csv")

# Select one sample (without the Class column)
sample = df.drop("Class", axis=1).iloc[[0]]

# Actual class
actual = df["Class"].iloc[0]

# Predict
prediction = model.predict(sample)

print("Actual Class:", actual)

if prediction[0] == 0:
    print("Predicted: Genuine Transaction")
else:
    print("Predicted: Fraud Transaction")