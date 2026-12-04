# TODO: RetailSense v2 — demand forecasting & replenishment

Details, acceptance criteria and verification: [plan.md](plan.md)
Working agreement: after every task, explain what / why / how / interview points in simple English.

## Phase 1: Foundation
- [x] **Task 1** — Skeleton, venv, copy the 5 CSVs from `D:\retail\...\data\raw`, convert to Parquet
- [x] **Task 2** — Data validation + EDA report (Dec 25 gaps, 84 dead series, zeros, holidays, paydays, earthquake)
- [x] **Task 3** — Leak-proof features (lags ≥ 16, per-series, holidays, oil, promo) + no-future-information tests

### ✅ Checkpoint 1 — rebuild from scratch works; leakage tests pass; review EDA and features

## Phase 2: Forecasting
- [x] **Task 4** — Baselines + rolling-origin evaluation harness (RMSLE / MAE / WAPE)
- [x] **Task 5** — LightGBM global model + MLflow tracking
- [x] **Task 6** — Model comparison table (adds ETS + tuned LightGBM)
- [x] **Task 7** — Prediction ranges (P10 / P50 / P90) + coverage check
- [ ] **Task 8** — SHAP explanations + `explain()`

### ✅ Checkpoint 2 — beats baselines in all 3 windows; 80% range covers ~80%; review

## Phase 3: Decisions and analysis
- [ ] **Task 9** — Replenishment policy + savings simulation (assumptions + sensitivity)
- [ ] **Task 10** — Inventory KPIs + ABC/XYZ segments (units-based)
- [ ] **Task 11** — Promotion-lift analysis (with placebo test)

### ✅ Checkpoint 3 — policy beats naive in simulation; assumptions reviewed

## Phase 4: Real-software side
- [ ] **Task 12** — DVC pipeline + params + MLflow registry (`champion`)
- [ ] **Task 13** — FastAPI + Docker (Docker 28.5.1 already installed)
- [ ] **Task 14** — GitHub Actions CI + data-validation gate
- [ ] **Task 15** — Drift monitoring (PSI / KS) with injected-shift test

### ✅ Checkpoint 4 — `dvc repro`, `docker run`, CI green, drift alert behaves

## Phase 5: Assistant and app
- [ ] **Task 16** — Read-only validated tools
- [ ] **Task 17** — Agent: Groq/Gemini switch, memory, grounding check, `/chat` endpoint (keys copied from the medical project's `.env`, never printed)
- [ ] **Task 18** — 30-question evaluation with report
- [ ] **Task 19** — React web app (Vite + TypeScript + MUI + Recharts): Forecast, Replenishment, Why, Ask (split 19a API additions / 19b pages if it grows)

### ✅ Checkpoint 5 — evaluation published; app works; review

## Phase 6: Communication
- [ ] **Task 20** — Model card + README (what is real vs assumed)
- [ ] **Task 21** — 3-minute demo video + resume bullets (verified numbers only)

### ✅ Checkpoint 6 — fresh clone reproduces results; human sign-off

## Later (not core — after Checkpoint 6)
- [ ] **L1** — Day-by-day replay with weekly retraining and drift alerts
- [ ] **L2** — Live demo deployment
- [ ] **L3** — PySpark feature pipeline + Airflow DAG

## Optional last module: shelf-photo detection (go/no-go)
- [ ] **V1** — Public dataset subset + own photos; leak-free split; thresholds written down first
- [ ] **V2** — YOLO on Colab; metrics + failure gallery
- [ ] **V3** — ONNX serving + stock-level logic + honest write-up (only if the gate passes)

## Decisions (2026-11-22)
- UI: **React** (fresh Vite + React + TypeScript app), not Streamlit
- Copying the Groq/Gemini keys from the medical project's `.env` into the new `.env`: **allowed** (never printed)
- `D:\retail` (incl. 12 GB zip) and `D:\Retail- sense`: **kept untouched**

## Open question
- Start: after the Olist core is done (default), or alternate between the two?
