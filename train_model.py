# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load dataset
df = pd.read_csv("dataset/creditcard.csv")

# Display first five rows
print("\nFirst Five Rows")
print(df.head())

# Dataset information
print("\nDataset Shape")
print(df.shape)

print("\nDataset Information")
df.info()

print("\nStatistical Summary")
print(df.describe())

# Check missing values
print("\nMissing Values")
print(df.isnull().sum())

# Class distribution
print("\nFraud vs Genuine Transactions")
print(df["Class"].value_counts())

# Plot class distribution
df["Class"].value_counts().plot(kind="bar")
plt.title("Fraud vs Genuine Transactions")
plt.xlabel("Class (0 = Genuine, 1 = Fraud)")
plt.ylabel("Count")
plt.show()

# Features and target
X = df.drop("Class", axis=1)
y = df["Class"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Train model
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
print("\nAccuracy")
print(accuracy_score(y_test, y_pred))

# Classification Report
print("\nClassification Report")
print(classification_report(y_test, y_pred))

# Confusion Matrix
print("\nConfusion Matrix")
print(confusion_matrix(y_test, y_pred))

# Save model
joblib.dump(model, "models/fraud_model.pkl")

print("\nModel Saved Successfully!")

# Test one sample
sample = X_test.iloc[[0]]

prediction = model.predict(sample)

print("\nSample Prediction")

if prediction[0] == 0:
    print("Genuine Transaction")
else:
    print("Fraud Transaction")