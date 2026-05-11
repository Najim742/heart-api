# Heart Disease Prediction API

This project implements a simple FastAPI service for heart disease prediction.
It includes Docker support and a training script that builds a logistic regression model from the UCI heart disease dataset.

## Project structure

- `app/` - FastAPI application code
- `model/` - saved model artifact
- `Dockerfile` - container image definition
- `docker-compose.yml` - local Docker compose service
- `requirements.txt` - Python dependencies
- `train_model.py` - script to train and save the model

## Local setup

1. Install dependencies in a Python environment:

```bash
python3 -m pip install -r requirements.txt
```

2. Train the model and save the artifact:

```bash
python3 train_model.py
```

3. Run the app locally:

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

4. Open Swagger UI at:

```
http://localhost:8000/docs
```

## Docker

Build and start the app:

```bash
docker-compose build
docker-compose up
```

Then visit:

```
http://localhost:8000/docs
```

## API endpoints

- `GET /health` - health check
- `GET /info` - model metadata and feature list
- `POST /predict` - returns `heart_disease` and optional `probability`

### Sample predict request

```bash
curl -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"age": 63, "sex": 1, "cp": 3, "trestbps": 145, "chol": 233, "fbs": 1, "restecg": 0, "thalach": 150, "exang": 0, "oldpeak": 2.3, "slope": 2, "ca": 0, "thal": 3}'
```

## Notes

- `train_model.py` downloads the UCI Heart Disease dataset and saves a trained model to `model/heart_model.joblib`.
- Train the model before running the app if `model/heart_model.joblib` is not present.
