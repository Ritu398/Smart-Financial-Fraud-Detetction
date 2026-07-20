import joblib
import pandas as pd

# Load the trained model
model = joblib.load("models/fraud_model.pkl")

# Load the dataset
df = pd.read_csv("dataset/creditcard.csv")

# Select only fraud transactions
fraud_df = df[df["Class"] == 1]

# Separate features and labels
X_fraud = fraud_df.drop("Class", axis=1)
y_fraud = fraud_df["Class"]

# Test the first 10 fraud transactions
predictions = model.predict(X_fraud.head(10))

print("=" * 50)
print("TESTING FRAUD TRANSACTIONS")
print("=" * 50)

for i in range(10):
    print(f"\nTransaction {i + 1}")
    print(f"Actual Class    : {y_fraud.iloc[i]} (Fraud)")

    if predictions[i] == 1:
        print("Prediction      : Fraud Transaction")
    else:
        print("Prediction      : Genuine Transaction")

    # Display confidence score (if supported)
    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(X_fraud.iloc[[i]])[0]
        print(f"Confidence (Fraud)   : {probability[1] * 100:.2f}%")
        print(f"Confidence (Genuine) : {probability[0] * 100:.2f}%")

    print("-" * 50)