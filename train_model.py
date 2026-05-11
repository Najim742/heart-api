import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import joblib

# Ensure model directory exists inside heart-api
os.makedirs("model", exist_ok=True)

# Load dataset (since heart.csv is in the same folder as train_model.py)
df = pd.read_csv("heart.csv")

# Split features and target
X = df.drop("target", axis=1)
y = df["target"]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Logistic Regression model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Save model into heart-api/model/
joblib.dump(model, "model/heart_model.joblib")
print("✅ Model saved to heart-api/model/heart_model.joblib")

# Quick test
loaded_model = joblib.load("model/heart_model.joblib")
print("Sample prediction:", loaded_model.predict([X_test.iloc[0]])[0])
