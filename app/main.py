from fastapi import FastAPI
import joblib
import numpy as np
from app.schemas import HeartInput

# Initialize FastAPI
app = FastAPI(title="Heart Disease Prediction API")

# Load the trained model
model = joblib.load("model/heart_model.joblib")

@app.get("/health")
def health():
    """Check service status"""
    return {"status": "ok"}

@app.get("/info")
def info():
    """Model info and features"""
    return {
        "model": "Logistic Regression",
        "features": list(HeartInput.__fields__.keys())
    }

@app.post("/predict")
def predict(data: HeartInput):
    """Predict heart disease presence"""
    features = np.array([[data.age, data.sex, data.cp, data.trestbps, data.chol,
                          data.fbs, data.restecg, data.thalach, data.exang,
                          data.oldpeak, data.slope, data.ca, data.thal]])
    prediction = model.predict(features)[0]
    return {"heart_disease": bool(prediction)}
