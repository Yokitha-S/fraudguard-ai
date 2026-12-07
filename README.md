# FraudGuard AI — Intelligent Credit Card Fraud Detection & Decision Policy Engine

An end-to-end machine learning and full-stack fintech application that detects fraudulent credit card transactions using the **ULB Credit Card Fraud Detection dataset** (`284,807` transactions, `0.1727%` fraud) and routes each transaction through a validated three-tier decision policy (**APPROVE**, **REVIEW**, **BLOCK**) with per-transaction **TreeSHAP** explainability.

---

## Architecture

- **ML Pipeline (`ml/`)**:
  - `ml/eda.py`: Analyzes class imbalance (`577.88:1`), transaction amounts, hourly patterns, and feature correlations.
  - `ml/preprocess.py`: Investigates data leakage (`1,081` exact duplicates removed before splitting; `Class` excluded from features; `RobustScaler` fit strictly inside training splits).
  - `ml/train.py`: Trains and compares **Logistic Regression**, **Random Forest**, **Gradient Boosting (HistGB)**, and **XGBoost** using 3-fold stratified cross-validation and validation **PR-AUC** selection.
  - `ml/policy.py`: Optimizes `t_review` (`0.05`) and `t_block` (`0.245`) on validation predictions to balance fraud capture against false-positive customer friction.
  - `ml/explain.py`: Computes exact per-transaction **TreeSHAP** (`pred_contribs=True`) feature attributions.
- **FastAPI Backend (`backend/`)**:
  - `GET /health`, `POST /predict`, `POST /predict/batch`, `GET /metrics`, `GET /model-info`, `GET /eda`, `GET /sample-transactions`.
- **React Frontend (`frontend/`)**:
  - Built with React, Vite, Tailwind CSS, and Recharts in a dark navy & blue fintech theme.
  - Supports real held-out transaction selection (no arbitrary PCA sliders), batch CSV upload, TreeSHAP feature attribution charts, model comparison, confusion matrix, and session prediction history.

---

## Model Evaluation Results

| Model | Val PR-AUC | Val ROC-AUC | Val Precision | Val Recall | Val F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.8134 | 0.9748 | 0.0543 | 0.8947 | 0.1023 |
| Random Forest | 0.8662 | 0.9428 | 0.9265 | 0.8289 | 0.8750 |
| Gradient Boosting | 0.8164 | 0.9571 | 0.4610 | 0.8553 | 0.5991 |
| **XGBoost (Selected)** | **0.8783** | **0.9679** | **0.9552** | **0.8421** | **0.8951** |

- **Untouched Test Set (`N = 56,746`, `95` fraud)** at `@0.50`: `PR-AUC = 0.8198`, `ROC-AUC = 0.9664`, `Precision = 0.9375`, `Recall = 0.7895`, `F1 = 0.8571`.
- **Three-Tier Policy on Untouched Test Set** (`t_review = 0.05`, `t_block = 0.245`):
  - `APPROVE`: `56,616` transactions (`18` fraud missed)
  - `REVIEW`: `42` transactions (`0` fraud, `42` legitimate routed to manual check)
  - `BLOCK`: `88` transactions (`77` fraud blocked, `87.50%` block precision, `81.05%` total fraud capture)

---

## Local Setup & Run

### 1. Run Backend (FastAPI)
```bash
pip install -r backend/requirements.txt
uvicorn backend.main:app --reload --port 8000
```

### 2. Run Frontend (React + Vite)
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`.

*(Optional) To re-run the ML pipeline from scratch, place `creditcard.csv` in `data/raw/creditcard.csv` and run `python -m ml.eda`, `python -m ml.preprocess`, `python -m ml.train`, and `python -m ml.policy`.*

---

## Deployment (GitHub + Render + Vercel)

1. **Push to GitHub**:
   ```bash
   git add .
   git commit -m "Initial FraudGuard AI release"
   git remote add origin https://github.com/<your-username>/fraudguard-ai.git
   git push -u origin main
   ```
2. **Deploy Backend on Render**:
   - Create a **New Web Service** connected to your GitHub repo.
   - Render auto-detects `render.yaml` (Build: `pip install -r backend/requirements.txt`, Start: `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`).
   - Copy your Render URL (e.g., `https://fraudguard-ai-api.onrender.com`).
3. **Deploy Frontend on Vercel**:
   - Import the same GitHub repo in Vercel with **Root Directory** set to `frontend`.
   - Add environment variable `VITE_API_URL` = your Render backend URL.
   - Deploy.
