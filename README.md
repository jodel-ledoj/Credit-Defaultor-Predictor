# Credit Card Default Prediction – AAI4001 Final Project (Group 7)

**Course:** AAI4001 Supervised Machine Learning, University of Technology, Jamaica
**Author:** Jodel Williams (2403271)  
**Repository:** https://github.com/jodel-ledoj/Credit-Defaultor-Predictor
**Task:** Binary classification – will a credit card client default on next month's payment?

Built on the UCI *Default of Credit Card Clients* dataset (Yeh, 2009; CC BY 4.0), the project is a methodological
prototype for early-warning credit-risk tools in Jamaican banks, building societies and credit unions.

## Results (held-out test set, 5,921 clients)

| Metric | Value |
|---|---|
| Final model | Tuned XGBoost pipeline (random undersampling), decision threshold 0.30 |
| F2 (primary metric) | **0.636** (training CV estimate 0.642) |
| Recall | 0.881 |
| Precision | 0.301 |
| ROC-AUC | 0.776 |

Predictions support **human review only** – not automated credit decisions.

## Repository contents

| File | Purpose |
|---|---|
| `AAI4001_FinalProject_Group7_IndustrialML.ipynb` | Full workflow: EDA, cleaning, pipeline, CV comparison, tuning, SHAP, test evaluation, export |
| `AAI4001_FinalProject_Group7_pipeline.joblib` | Serialized pipeline (undersampling + preprocessing + XGBoost) |
| `AAI4001_FinalProject_Group7_threshold.joblib` | Decision threshold chosen on cross-validated training predictions |
| `AAI4001_FinalProject_Group7_feature_defaults.joblib` | Training medians used by the Streamlit form for features it does not ask for |
| `AAI4001_FinalProject_Group7_fastapi.py` | FastAPI backend: `GET /health`, `POST /predict` |
| `AAI4001_FinalProject_Group7_frontend.py` | Streamlit interface for non-technical users |
| `tests/test_api.py` | Automated API tests (valid predictions + input validation) |
| `data/` | Copy of the original UCI `.xls` (fallback if the UCI download is unavailable) |
| `requirements.txt` | Pinned dependency versions (Python ≥ 3.12) |

## Running the notebook
Open the notebook in Google Colab and choose **Runtime → Run all**. It downloads the data directly from UCI
(falling back to `data/` when run from a clone of this repository) and runs top-to-bottom in about 2 minutes.

## Running the API and frontend locally

**Windows (double-click):** `setup_windows.bat` once, then `run_api.bat`, then `run_frontend.bat` in a second window.

**Any OS (terminal):**
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn AAI4001_FinalProject_Group7_fastapi:app --reload                        # terminal 1
streamlit run AAI4001_FinalProject_Group7_frontend.py                           # terminal 2
```
**Important – regenerate the model file on the machine that serves it.** XGBoost stores itself inside a
joblib/pickle file as a platform-specific memory snapshot, so a `.joblib` saved on Linux (e.g. Colab) may fail to
load on Windows with `XGBoostError: input stream corrupted`. On Windows, double-click `rebuild_model_windows.bat`
once after setup: it runs the notebook locally and rewrites `AAI4001_FinalProject_Group7_pipeline.joblib`.

API documentation: http://127.0.0.1:8000/docs · Frontend: http://localhost:8501 · Tests: `python -m pytest -q`

Example request:
```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"LIMIT_BAL\": 10000, \"SEX\": 2, \"EDUCATION\": 3, \"MARRIAGE\": 1, \"AGE\": 41, \"PAY_0\": -1, \"PAY_2\": 2, \"PAY_3\": -1, \"PAY_4\": -1, \"PAY_5\": 2, \"PAY_6\": 2, \"BILL_AMT1\": 1838, \"BILL_AMT2\": 1651, \"BILL_AMT3\": 172, \"BILL_AMT4\": 2034, \"BILL_AMT5\": 2069, \"BILL_AMT6\": 1891, \"PAY_AMT1\": 0, \"PAY_AMT2\": 179, \"PAY_AMT3\": 2034, \"PAY_AMT4\": 214, \"PAY_AMT5\": 0, \"PAY_AMT6\": 283}"
```

## Data source and licence
Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C55S3H – licensed under CC BY 4.0. Transformations applied are documented in the notebook.
