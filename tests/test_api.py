# Tests for the FastAPI backend. Run from the project folder with:  python -m pytest -q
import math
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from AAI4001_FinalProject_Group7_fastapi import app

client = TestClient(app)

# A client with repeated late payments and a low limit
HIGH_RISK = {
    'LIMIT_BAL': 10000, 'SEX': 2, 'EDUCATION': 3, 'MARRIAGE': 1, 'AGE': 41,
    'PAY_0': 2, 'PAY_2': 2, 'PAY_3': 2, 'PAY_4': 2, 'PAY_5': 2, 'PAY_6': 2,
    'BILL_AMT1': 9800, 'BILL_AMT2': 9500, 'BILL_AMT3': 9200, 'BILL_AMT4': 8900,
    'BILL_AMT5': 8600, 'BILL_AMT6': 8300,
    'PAY_AMT1': 0, 'PAY_AMT2': 0, 'PAY_AMT3': 0, 'PAY_AMT4': 0, 'PAY_AMT5': 0, 'PAY_AMT6': 0}

# A client with a high limit who pays on time every month
LOW_RISK = {
    'LIMIT_BAL': 500000, 'SEX': 2, 'EDUCATION': 1, 'MARRIAGE': 2, 'AGE': 35,
    'PAY_0': -1, 'PAY_2': -1, 'PAY_3': -1, 'PAY_4': -1, 'PAY_5': -1, 'PAY_6': -1,
    'BILL_AMT1': 15000, 'BILL_AMT2': 12000, 'BILL_AMT3': 14000, 'BILL_AMT4': 11000,
    'BILL_AMT5': 13000, 'BILL_AMT6': 10000,
    'PAY_AMT1': 12000, 'PAY_AMT2': 14000, 'PAY_AMT3': 11000, 'PAY_AMT4': 13000,
    'PAY_AMT5': 10000, 'PAY_AMT6': 12000}


def test_health():
    r = client.get('/health')
    assert r.status_code == 200
    assert r.json()['status'] == 'ok'


def test_high_risk_client_is_flagged():
    r = client.post('/predict', json=HIGH_RISK)
    assert r.status_code == 200
    assert r.json()['prediction'] == 1


def test_low_risk_client_is_not_flagged():
    r = client.post('/predict', json=LOW_RISK)
    assert r.status_code == 200
    assert r.json()['prediction'] == 0


def test_missing_field_is_rejected():
    bad = {k: v for k, v in HIGH_RISK.items() if k != 'AGE'}
    assert client.post('/predict', json=bad).status_code == 422


@pytest.mark.parametrize('field, value', [
    ('AGE', 'forty'),    # wrong type
    ('SEX', 3),          # not a valid code
    ('EDUCATION', 5),    # undocumented code removed during cleaning
    ('PAY_0', 10),       # outside the documented range
    ('PAY_AMT1', -50),   # payments cannot be negative
    ('LIMIT_BAL', 0),    # credit limit must be above zero
])
def test_invalid_values_are_rejected(field, value):
    assert client.post('/predict', json={**HIGH_RISK, field: value}).status_code == 422


def test_explain_matches_prediction():
    p = client.post('/predict', json=HIGH_RISK).json()['default_probability']
    r = client.post('/explain', json=HIGH_RISK)
    assert r.status_code == 200
    body = r.json()
    assert len(body['contributions']) == 23
    # base value + all contributions should give back the predicted probability
    log_odds = body['base_value'] + sum(c['value'] for c in body['contributions'])
    assert abs(1 / (1 + math.exp(-log_odds)) - p) < 0.01


def test_explain_rejects_bad_input():
    assert client.post('/explain', json={**HIGH_RISK, 'SEX': 3}).status_code == 422
