# AAI4001 Final Project - Group 7 (Jodel Williams, 2403271)
# FastAPI backend for the credit card default prediction pipeline.
# Run from this folder with:  uvicorn AAI4001_FinalProject_Group7_fastapi:app --reload
# Interactive docs:           http://127.0.0.1:8000/docs

from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title='Credit Card Default Prediction API')

try:
    pipeline = joblib.load('AAI4001_FinalProject_Group7_pipeline.joblib')
    threshold = joblib.load('AAI4001_FinalProject_Group7_threshold.joblib')
    load_error = None
except Exception as e:
    # Keep the API running so /health can explain the problem.
    # A pipeline with XGBoost should be saved on the same machine that loads it.
    pipeline, threshold = None, None
    load_error = f'{type(e).__name__}: {e}'

PayStatus = Literal[-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]


class Client(BaseModel):
    # All 23 fields are required. Pydantic rejects missing fields, wrong types and codes outside these values.
    LIMIT_BAL: float = Field(gt=0)
    SEX: Literal[1, 2]
    EDUCATION: Literal[1, 2, 3, 4]
    MARRIAGE: Literal[1, 2, 3]
    AGE: int = Field(ge=18, le=100)
    PAY_0: PayStatus
    PAY_2: PayStatus
    PAY_3: PayStatus
    PAY_4: PayStatus
    PAY_5: PayStatus
    PAY_6: PayStatus
    BILL_AMT1: float
    BILL_AMT2: float
    BILL_AMT3: float
    BILL_AMT4: float
    BILL_AMT5: float
    BILL_AMT6: float
    PAY_AMT1: float = Field(ge=0)
    PAY_AMT2: float = Field(ge=0)
    PAY_AMT3: float = Field(ge=0)
    PAY_AMT4: float = Field(ge=0)
    PAY_AMT5: float = Field(ge=0)
    PAY_AMT6: float = Field(ge=0)


@app.get('/health')
def health():
    if pipeline is None:
        return {'status': 'error', 'model_loaded': False, 'detail': load_error}
    return {'status': 'ok', 'model_loaded': True, 'threshold': threshold}


@app.post('/predict')
def predict(c: Client):
    if pipeline is None:
        raise HTTPException(status_code=503, detail=f'Model not loaded: {load_error}')
    # Selecting columns by name keeps the order the model was trained on
    X = pd.DataFrame([c.model_dump()])[list(pipeline.feature_names_in_)]
    p = float(pipeline.predict_proba(X)[0][1])
    prediction = int(p >= threshold)
    return {
        'default_probability': round(p, 4),
        'prediction': prediction,
        'label': 'Likely to default - flag for review' if prediction == 1 else 'Unlikely to default',
        'threshold': threshold
    }
