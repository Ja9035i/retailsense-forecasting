# Implementation Plan: RetailSense v2 — Demand Forecasting & Replenishment (new project)

## Overview
A new, clean portfolio project for Data Scientist / ML Engineer (and AI Engineer) roles. It uses the
public **Favorita grocery sales** data (54 stores × 33 product families = 1,782 series, 2013-01-01 →
2017-08-15) to answer one business question:

**"How much of each product will each store sell in the next 16 days, how sure are we, and how much
should we reorder so we neither run out nor overstock?"**

Core deliverables: a correctly built forecast (per store and product family, tested against simple
guesses), prediction ranges, a reorder decision layer with a simulated savings test, explanations
(SHAP), a promotion-lift analysis, retail inventory KPIs, real-software habits (reproducible pipeline,
Docker, tests, CI, model versions, drift alerts), a tool-using AI assistant that is evaluated on 30
questions, a small web app, a model card, README and a 3-minute demo video.

This **replaces** the old RetailSense (`D:\retail`, `D:\Retail- sense`), whose forecast mixed up stores and
products, whose chatbot was keyword matching, and whose shelf detection was a box-count rule. The old
folders stay untouched as an archive.

## Working agreement (this is the user's learning project)
After every task, explain in simple English: **what** was done, **why** (what interviewers look for),
**how** it works, and **what to remember for interviews**. Define each new term the first time it appears.

## What the data looks like (checked 2026-11-22)
| Fact | Value | Why it matters |
|---|---|---|
| Rows / series | 3,000,888 rows · 1,782 series | Too many for one model each → one **global** model |
| Dates | 2013-01-01 → 2017-08-15 (1,684 days) | Christmas Day (Dec 25) is **missing in all 4 years** → handle gaps |
| Zero-sales share | 31.3% of rows; 84 series sold **nothing** in the last 90 days | Zero-heavy data; dead series need a rule |
| Promotions | `onpromotion` > 0 in 20.4% of rows | Known in the future (also given for the test period) |
| Extra files | `stores.csv` (city, state, type, cluster), `oil.csv` (3.5% missing), `holidays_events.csv` (350 rows, 12 transferred) | Features; transferred holidays must be handled correctly |
| Test file | 2017-08-16 → 2017-08-31, **no sales column** | We cannot score it; we evaluate on held-out windows instead |
| Not available | prices, costs, on-hand inventory | Replenishment economics must be **assumed and labelled as assumptions** |

Environment: Python 3.12.10, Git, Docker 28.5.1 installed; 23 GB RAM; 234 GB free on D:; RTX 5050 GPU
(not needed for the core). DVC is not installed yet.

## Architecture Decisions
- **New repo/folder:** `D:\retailsense-forecasting` → GitHub `retailsense-forecasting`. Python package `retailsense` in `src/`.
- **Forecast strategy: "direct, 16 days ahead", leak-proof.** Every feature for a target day uses only
  information available **16 days earlier** (lags start at 16), plus things known in advance
  (promotions, calendar, holidays). This prevents the classic hidden leak of using yesterday's sales to
  "forecast" 2 weeks ahead — which is exactly the bug in the old project.
- **One global LightGBM model** on `log1p(sales)` (so the error metric RMSLE becomes plain RMSE), with store
  and family as categories. Not 1,782 separate models.
- **Evaluation:** rolling-origin validation — three 16-day windows ending 2017-08-15, 2017-07-30 and
  2017-07-14 (i.e. 07-31→08-15, 07-15→07-30, 06-29→07-14); training uses only data **before** each window.
  Metrics: RMSLE (the competition metric), MAE, WAPE; always shown per product family.
- **Baselines first:** last-value, 7-day seasonal-naive, 4-week average, then a classical model (ETS) on a
  subset. LightGBM only counts if it clearly beats them.
- **Prediction ranges:** LightGBM quantile models (P10 / P50 / P90) with a coverage check and a simple
  calibration (conformal) fix if the 80% range does not cover ~80%.
- **Explanations:** SHAP (global and per series).
- **Replenishment:** order-up-to policy using the forecast and the P90 range; compared with a naive policy in
  a backtest. Costs and lead time are **assumptions**, varied in a sensitivity table.
- **Reproducibility:** `params.yaml` + DVC pipeline (local), MLflow tracking and model registry (local SQLite,
  alias `champion`), seeds fixed, time-based splits only.
- **Software quality:** pytest on small synthetic data (CI never needs the 122 MB file), ruff, GitHub Actions,
  Docker, Pydantic-validated FastAPI.
- **Drift monitoring:** PSI / KS statistics with scipy (testable); an optional Evidently report on top.
- **AI assistant:** read-only tools over real outputs, LLM chosen by `LLM_PROVIDER=groq|gemini` (same switch and
  `LLM_TIMEOUT` lessons as the medical project; model names come from `.env` because they change); grounding check
  (every number in an answer must come from a tool result); LLM replies cached so evaluations rerun free.
- **UI: React (decided 2026-11-22).** A fresh **Vite + React + TypeScript** app in `web/`, using Material UI and Recharts (both used in the
  old app). The old frontend is Create React App, which is no longer maintained, so we reuse its *ideas* (layout, sidebar, chart pages), not
  its code. The React app only talks to the FastAPI backend (CORS enabled); it never reads model files directly. Node 25.2.1 / npm 11.6.2 are installed.
- **Secrets & data:** `.env` and `data/` are gitignored; the README documents where to download the data.

## Repository Layout (target)
```
data/raw/ data/processed/ (gitignored / DVC)      params.yaml  dvc.yaml  pyproject.toml  .env.example
src/retailsense/{data,features,models,decision,analysis,serving,agent,monitoring}/
web/ (React + Vite)   notebooks/ (EDA, promo-lift)      tests/      eval/ (assistant questions + runner)
reports/ (eda, model_comparison, intervals, replenishment, abc_xyz, promo_lift, drift, agent_eval, model_card)
Dockerfile  docker-compose.yml  .github/workflows/ci.yml  README.md
```

## Dependency Graph
```
raw CSVs ─► Parquet ─► validation/EDA ─► leak-safe features ─► baselines + evaluation harness
                                                   │                       │
                                                   └──────────► LightGBM (point) ──┬──► model comparison
                                                                                    ├──► quantile ranges
                                                                                    └──► SHAP explanations
                    ranges + point forecast ──► replenishment simulation ──► KPIs + ABC/XYZ
                    cleaned data ───────────────► promotion-lift analysis (independent branch after features)
 everything above ──► DVC pipeline + MLflow registry ──► API + Docker ──► CI/tests ──► drift monitoring
 API/library ──► assistant tools ──► agent (LLM + grounding) ──► 30-question evaluation ──► React web app
 ──► model card + README ──► demo video
```

## Task List

### Phase 1: Foundation
- [x] Task 1: Project skeleton, environment, data copy and Parquet conversion
- [x] Task 2: Data validation and EDA report
- [x] Task 3: Leak-proof feature table

### Checkpoint 1: Foundation
- [x] `python -m retailsense.data.prepare` and the feature build run from scratch; all tests pass
- [x] A "no future information" test proves features never look past the forecast origin
- [ ] Human review of the EDA findings and feature list

### Phase 2: Forecasting
- [x] Task 4: Baselines and the evaluation harness
- [x] Task 5: LightGBM global model with MLflow tracking
- [x] Task 6: Model comparison table
- [ ] Task 7: Prediction ranges (quantiles) with a coverage check
- [ ] Task 8: SHAP explanations

### Checkpoint 2: Forecasting works
- [x] LightGBM beats every baseline on RMSLE in all three windows (or the gap is honestly explained)
- [x] The 80% range covers roughly 80% of actual values
- [ ] Human review of the results table

### Phase 3: Decisions and analysis
- [x] Task 9: Replenishment policy and savings simulation
- [x] Task 10: Inventory KPIs and ABC/XYZ segments
- [x] Task 11: Promotion-lift analysis

### Checkpoint 3: Decision story
- [x] Reorder policy beats the naive policy in the simulation, with assumptions and sensitivity shown
- [ ] Human review: are the assumptions believable and clearly labelled?

### Phase 4: Real-software side (MLOps)
- [ ] Task 12: Reproducible pipeline (DVC + params + MLflow registry)
- [ ] Task 13: API and Docker
- [ ] Task 14: CI and data-validation gate
- [ ] Task 15: Drift monitoring

### Checkpoint 4: MLOps
- [ ] `dvc repro` rebuilds everything; `docker run` serves the champion model; CI is green
- [ ] Drift alert stays quiet on normal data and fires on injected change

### Phase 5: Assistant and app
- [ ] Task 16: Assistant tools (read-only, validated)
- [ ] Task 17: Agent with LLM switch and grounding check
- [ ] Task 18: 30-question assistant evaluation
- [ ] Task 19: React web app (Forecast, Replenishment, Why, Ask)

### Checkpoint 5: Assistant and app
- [ ] Evaluation report published; the app's four pages work on real outputs; human review

### Phase 6: Communication
- [ ] Task 20: Model card and README
- [ ] Task 21: Demo video and resume bullets

### Checkpoint 6: Core complete
- [ ] Fresh clone + README reproduces the results; every resume number is verified; human sign-off

### Later (not core — start only after Checkpoint 6)
- [ ] L1: Day-by-day replay simulation with weekly retraining and drift alerts
- [ ] L2: Live demo deployment
- [ ] L3: PySpark feature pipeline + Airflow DAG

### Optional last module: shelf-photo detection (go/no-go)
- [ ] V1: Dataset (public subset + own photos), leak-free split, go/no-go thresholds written down first
- [ ] V2: Train YOLO on Colab; metrics and failure gallery
- [ ] V3: Serving, stock-level logic, honest write-up (only if the gate passes)

---

## Task Details

### Task 1: Project skeleton, environment, data copy and Parquet conversion
**In simple words:** set up a tidy project box and turn the big CSV files into a faster format.
**Description:** `git init`, venv, `pyproject.toml`/`requirements.txt`, `.gitignore`, `.env.example`; copy the five
raw CSVs from the old project into `data/raw/`; `retailsense.data.prepare` converts them to Parquet with correct types.
**Acceptance criteria:**
- [ ] One command creates the Parquet files; row counts equal the CSV counts (3,000,888 train rows)
- [ ] `data/`, `.env`, the venv and MLflow files are gitignored
- [ ] README stub explains where the data came from (Kaggle: Store Sales – Time Series Forecasting)
**Verification:** `pytest tests/test_prepare.py` (row counts, dtypes on a tiny sample) · `git status` clean
**Dependencies:** None · **Files:** `pyproject.toml`, `.gitignore`, `.env.example`, `src/retailsense/data/prepare.py`, `tests/test_prepare.py` · **Scope:** Small

### Task 2: Data validation and EDA report
**In simple words:** look at the data carefully and write down its problems before modelling.
**Description:** validation functions (expected columns, no duplicate store-family-date, dates, non-negative sales,
known gaps); EDA notebook covering gaps (Dec 25), zero runs, dead series (84), promotions, holidays (transferred ones),
oil gaps, paydays (15th / month-end), and the April 2016 earthquake period; `reports/eda.md` with decisions per issue.
**Acceptance criteria:**
- [ ] Each check is a tested function (tiny synthetic frames)
- [ ] Report lists every issue, how many rows it touches, and the chosen treatment
- [ ] Series that are dead/not launched are flagged with an explicit rule (e.g. zero for ≥ 90 days → forecast 0)
**Verification:** `pytest tests/test_validation.py` · `jupyter nbconvert --execute` · human review of the report
**Dependencies:** 1 · **Files:** `src/retailsense/data/validate.py`, `notebooks/01_eda.ipynb`, `reports/eda.md`, `tests/test_validation.py` · **Scope:** Medium

### Task 3: Leak-proof feature table
**In simple words:** build the clues the model learns from, using only what we would really know at forecast time.
**Description:** per-series features computed with `groupby` (never across series): lags from 16 days (16, 21, 28, 35),
rolling means/std shifted by 16, promotion today and recent promo share, calendar (day of week, month, payday,
Dec/Jan effects), holidays (local/regional/national, transferred handled), oil price (last known at origin), store metadata.
**Acceptance criteria:**
- [ ] A test proves each feature for date *d* uses sales only up to *d − 16*
- [ ] A test proves features of one series never mix values from another (the old bug)
- [ ] The feature table builds for all 1,782 series in reasonable time and memory (23 GB RAM)
**Verification:** `pytest tests/test_features.py` (synthetic series with known answers) · row count equals Task 1 minus warm-up rows
**Dependencies:** 2 · **Files:** `src/retailsense/features/build.py`, `tests/test_features.py`, `reports/features.md` · **Scope:** Medium

### Task 4: Baselines and the evaluation harness
**In simple words:** measure how good simple guesses are, so we know what "better" means.
**Description:** baselines (last value, 7-day seasonal-naive, 4-week average); rolling-origin windows as in Architecture
Decisions; metrics RMSLE / MAE / WAPE overall and per family; results saved to `reports/baselines.md`.
**Acceptance criteria:**
- [ ] The harness is model-agnostic (takes any function that returns predictions)
- [ ] Metrics verified on a toy series with hand-computed answers
- [ ] Training data never includes any day on/after a window's start (test-enforced)
**Verification:** `pytest tests/test_metrics.py tests/test_windows.py` · results table reviewed
**Dependencies:** 3 · **Files:** `src/retailsense/models/baselines.py`, `src/retailsense/models/evaluate.py`, `tests/` · **Scope:** Medium

### Task 5: LightGBM global model with MLflow tracking
**Finding from Task 4:** bar to beat is `weekday_mean_4` (mean RMSLE 0.466; windows 0.425 / 0.443 / 0.531). The newest window is harder mainly because SCHOOL AND OFFICE SUPPLIES jumps at back-to-school (about 248 to 3,237 units/day; without that family the windows score 0.422 / 0.429 / 0.436). A yearly or season signal may be needed; check this family separately.
**In simple words:** teach one model to predict all shops and products, and record every experiment.
**Description:** train LightGBM on `log1p(sales)` with the Task 3 features; early stopping on the *previous* window only;
log params, metrics and the model to MLflow; error by family, store type and promo/no-promo.
**Acceptance criteria:**
- [ ] Beats the best baseline on RMSLE in each of the 3 windows, or the report says honestly where and why not
- [ ] Every run is in MLflow with its params and metrics; a fixed seed reproduces the score
- [ ] Predictions are clipped at 0 and expanded back with `expm1`
**Verification:** `pytest tests/test_train.py` (tiny data, fast) · compare MLflow runs · leakage test from Task 3 still passes
**Dependencies:** 3, 4 · **Files:** `src/retailsense/models/train.py`, `params.yaml`, `tests/test_train.py` · **Scope:** Medium

### Task 6: Model comparison table
**Finding from Task 5:** LightGBM (all history) mean RMSLE 0.392 vs 0.466 for the baseline; windows 0.377 / 0.397 / 0.401. Training start chosen on earlier windows: all history 0.385 vs from 2015-06-01 0.389. These three windows have now been scored once; tune only on earlier windows.
**In simple words:** one table that shows which model is best and by how much.
**Description:** add a classical model (ETS) on a sample of series, plus a lightly tuned LightGBM (small, time-based search);
final table: model, RMSLE per window, mean, WAPE, training time; short written ranking.
**Acceptance criteria:**
- [ ] Same windows and metrics for every model; table saved to `reports/model_comparison.md`
- [ ] Tuning never looks at the windows used for final scoring
**Verification:** table regenerates with one command · human review
**Dependencies:** 5 · **Files:** `src/retailsense/models/compare.py`, `reports/model_comparison.md` · **Scope:** Small–Medium

### Task 7: Prediction ranges (quantiles) with a coverage check
**Finding from Task 6:** the default LightGBM settings stay (tuning on 05-28/06-13: default 0.385, others 0.387-0.389). Final mean RMSLE 0.392 vs 0.466 best baseline; on 150 sampled series LightGBM 0.388, ETS 0.423, baseline 0.448. Build the quantile models on the default settings.
**In simple words:** give "between 80 and 130 units", and check that the range is honest.
**Description:** LightGBM quantile models for P10 / P50 / P90; coverage and width per window and per segment;
conformal calibration if coverage is off.
**Acceptance criteria:**
- [x] The P10–P90 range covers 80% ± 5 points of actual values in each window (after calibration if needed)
- [x] Quantiles never cross (P10 ≤ P50 ≤ P90)
- [x] A coverage plot and table in `reports/intervals.md`
**Verification:** `pytest tests/test_intervals.py` · report review
**Dependencies:** 5 · **Files:** `src/retailsense/models/quantile.py`, `reports/intervals.md`, `tests/test_intervals.py` · **Scope:** Medium

### Task 8: SHAP explanations
**Finding from Task 7:** calibrated P10-P90 coverage is 0.815 / 0.789 / 0.792 (live series 0.807 / 0.779 / 0.782). Weaker for series over 1000 units a day (0.71) and promotion rows (0.75); revisit before Task 9 uses P90 for safety stock. P50 mean RMSLE 0.390.
**In simple words:** show what pushed each prediction up or down.
**Description:** global SHAP summary; `explain(store, family, date)` returns the top 5 drivers in plain words
("promotion today: +18%", "same weekday 4 weeks ago: +9%").
**Acceptance criteria:**
- [x] Promotion and day-of-week appear among top drivers (sanity check; otherwise investigate)
- [x] `explain()` output sums close to the model's prediction (SHAP additivity test)
- [x] Handles unknown store/family with a clear error
**Verification:** `pytest tests/test_explain.py` · global plot reviewed
**Dependencies:** 5 · **Files:** `src/retailsense/models/explain.py`, `tests/test_explain.py`, `reports/explanations.md` · **Scope:** Small–Medium

### Task 9: Replenishment policy and savings simulation
**Finding from Task 8:** `onpromotion` ranks 5th and `day_of_week` 8th of 30 by mean |SHAP|; the weekly pattern is partly carried by same-weekday lags (lag_21/28/35). Saved model: `models/lightgbm.txt` (not committed; rebuild with `python -m retailsense.models.explain --retrain`). Before using P90 for safety stock, note its weaker coverage on big sellers (Task 7).
**In simple words:** turn the forecast into "how much to order", and test it against a naive way.
**Description:** order-up-to policy: target = forecast over (lead time + review period) + safety stock from the P90–P50 gap;
naive policy = recent average. Simulate day by day over the validation windows. Assumptions are written first: lead time,
holding cost per unit-day, stock-out cost, and the rule that observed sales stand in for demand. Sensitivity over cost ratios.
**Acceptance criteria:**
- [x] KPIs per policy: fill rate, stock-out rate, average days of cover, total cost
- [x] Results reproduce with fixed seeds; assumptions listed in `reports/replenishment.md`
- [x] Sensitivity table shows when the smart policy stops winning (honest limits)
**Verification:** `pytest tests/test_policy.py` (hand-checked 3-day example) · report review
**Dependencies:** 5, 7 · **Files:** `src/retailsense/decision/policy.py`, `src/retailsense/decision/simulate.py`, `tests/test_policy.py`, `reports/replenishment.md` · **Scope:** Medium–Large (split if it grows)

### Task 10: Inventory KPIs and ABC/XYZ segments
**Finding from Task 9:** on assumed costs (lead time 2, stock-out/holding 10) the forecast rule (k=1) costs 33% less than the best naive buffer; it loses at cost ratios 1 and 100 with k fixed, and the gain shrinks to 2% at lead time 7. Weighted by units, so big sellers dominate.
**In simple words:** group products by importance and by how steady their sales are.
**Description:** ABC by share of **units** sold (no prices in this data), XYZ by variability (coefficient of variation of weekly
sales); forecast accuracy and policy results per segment.
**Acceptance criteria:**
- [x] Every series falls in exactly one segment; segment shares sum to 100%
- [x] Segment rules documented, including that ABC uses units, not revenue
- [x] Accuracy and simulation results shown per segment
**Verification:** `pytest tests/test_segments.py` · table review
**Dependencies:** 5, 9 · **Files:** `src/retailsense/analysis/segments.py`, `tests/test_segments.py`, `reports/abc_xyz.md` · **Scope:** Small

### Task 11: Promotion-lift analysis
**Finding from Task 10:** AX is 227 series (13%) but 79% of units, WAPE 0.104, yet its range covers only 0.72. CZ is hardest (WAPE 0.43, forecasts 30% low).
**In simple words:** find out whether promotions really increase sales, and by how much.
**Description:** regression on `log1p(sales)` with store-family and date effects, controlling for day of week and holidays;
estimate % lift with a confidence interval; placebo test (future promotions should not "cause" today's sales); limits stated
(promotions are not randomly assigned).
**Acceptance criteria:**
- [x] Lift reported overall and for the top families, with confidence intervals
- [x] Placebo coefficient is near zero; if not, the report says so and weakens the claim
- [x] A plain-English conclusion with limitations
**Verification:** notebook executes · `pytest tests/test_promo.py` (synthetic data with a known lift is recovered)
**Dependencies:** 3 · **Files:** `src/retailsense/analysis/promo_lift.py`, `notebooks/02_promo_lift.ipynb`, `tests/test_promo.py`, `reports/promo_lift.md` · **Scope:** Medium

**Result of Task 11:** main model +14.3% (placebo +0.1%, passes); store-family + date effects only +24% fails its placebo. Top-10 families by units show -0.7% to +2.9% on the yes/no measure because many are on promotion most days; item-count measure added afterwards (exploratory).

### Task 12: Reproducible pipeline (DVC + params + MLflow registry)
**In simple words:** one command rebuilds everything and remembers each version.
**Description:** `dvc.yaml` stages (prepare → features → train → evaluate → quantile → explain → simulate), `params.yaml`,
MLflow registry with alias `champion`.
**Acceptance criteria:**
- [x] `dvc repro` runs end to end; changing one parameter reruns only the needed stages
- [x] The champion model can be loaded by alias; metrics files are tracked
**Verification:** run `dvc repro` twice (second run does nothing) · change a param and observe partial rerun
**Dependencies:** 5, 7, 8, 9 · **Files:** `dvc.yaml`, `params.yaml`, `src/retailsense/models/registry.py` · **Scope:** Medium

### Task 13: API and Docker
**In simple words:** let other programs ask for forecasts, inside a box that runs anywhere.
**From Task 12:** a full `dvc repro` reproduced the data, model and reports on the same machine. `load_champion()` reads the local `mlflow.db`, which a container will not have unless it is copied or `models/lightgbm.txt` is used instead. The newest trained model always becomes champion.
**Description:** FastAPI `/health`, `/forecast` (store, family, horizon → P10/P50/P90 + top drivers), `/replenish`;
Pydantic validation; CORS for the web app; Dockerfile + compose; latency measured.
**Acceptance criteria:**
- [x] `docker compose up` serves the champion model; bad input → 422, unknown store → 404 (tested)
- [x] Container starts without the raw data file (uses the model and a small lookup table)
- [x] p95 latency per request reported
**Verification:** `pytest tests/test_api.py` · `docker compose up` + `curl` · confirm Docker/WSL2 works first
**Dependencies:** 12 · **Files:** `src/retailsense/serving/api.py`, `Dockerfile`, `docker-compose.yml`, `tests/test_api.py` · **Scope:** Medium

### Task 14: CI and data-validation gate
**In simple words:** tests run automatically on every change, and bad data stops the pipeline.
**Status 2026-12-04:** built and committed locally. The gate runs inside the `prepare` stage. Both CI jobs were rehearsed in Linux containers (121 tests pass). Not done: no GitHub repository yet, so CI has never run there.
**From Task 13:** the Docker build copies `models/serving`, which is not in git and needs the Kaggle data. The CI smoke test must first make a small bundle from synthetic data (`save_bundle`, as in tests/test_api.py).
**Description:** GitHub Actions: ruff, pytest (synthetic fixtures only), Docker build smoke test; the validation from Task 2
becomes a pipeline stage that fails on broken schema.
**Acceptance criteria:**
- [ ] CI green on a pull request; a deliberately broken schema makes the pipeline fail (test)
- [ ] CI finishes in a few minutes without the large dataset
**Verification:** open a PR on GitHub and read the checks · run the failure test locally
**Dependencies:** 13 · **Files:** `.github/workflows/ci.yml`, `tests/test_gate.py` · **Scope:** Small

### Task 15: Drift monitoring
**In simple words:** raise an alert when new data starts to look different from what the model learned.
**Description:** PSI per feature and KS test on predictions: last 28 days vs training period; markdown/HTML drift report;
scenario test that injects a shift.
**Acceptance criteria:**
- [ ] No alert comparing a period with itself; alert fires on the injected shift (tests)
- [ ] Thresholds (e.g. PSI > 0.2) documented and configurable
**Verification:** `pytest tests/test_drift.py` · view `reports/drift.md`
**Dependencies:** 3, 12 · **Files:** `src/retailsense/monitoring/drift.py`, `tests/test_drift.py`, `reports/drift.md` · **Scope:** Small–Medium

### Task 16: Assistant tools (read-only, validated)
**In simple words:** the safe "lookup buttons" the assistant is allowed to press.
**Description:** `get_forecast`, `get_replenishment_plan`, `explain_forecast`, `get_promo_lift`, `get_stockout_risk`,
`compare_stores`: plain functions over saved outputs, strict input validation (valid store numbers and family names), JSON results.
**Acceptance criteria:**
- [ ] Each tool has unit tests, including invalid inputs and edge cases
- [ ] Tools never write anything or touch the network
**Verification:** `pytest tests/test_tools.py`
**Dependencies:** 7, 8, 9, 11, 12 · **Files:** `src/retailsense/agent/tools.py`, `tests/test_tools.py` · **Scope:** Small–Medium

### Task 17: Agent with LLM switch and grounding check
**In simple words:** an assistant that picks the right lookup, answers only from the numbers it got, and says no when unsure.
**Description:** provider switch (Groq / Gemini via `.env`, timeout, retries, response cache); tool-calling loop; session memory;
grounding verifier (every number in the answer must appear in tool results); refusal of out-of-scope questions.
A `/chat` API endpoint (session id in; answer + tool trace out) is what the web app will call.
**Acceptance criteria:**
- [ ] With a fake LLM: correct tool chosen, memory works, a made-up number is caught and corrected or refused
- [ ] Real-LLM smoke test works for both providers; keys come from `.env` only
**Verification:** `pytest tests/test_agent.py` · manual chat of 5 questions
**Dependencies:** 16 · **Files:** `src/retailsense/agent/llm.py`, `src/retailsense/agent/agent.py`, `src/retailsense/serving/chat.py`, `tests/test_agent.py` · **Scope:** Medium

### Task 18: 30-question assistant evaluation
**In simple words:** a fair exam for the assistant, with a score.
**Description:** `eval/questions.yaml` (30: lookups, replenishment, explanations, promotions, comparisons, out-of-scope, invalid input),
expected tool and expected numbers; runner reports tool-choice accuracy, argument accuracy, numeric faithfulness, refusal accuracy,
latency and cost; cached replies make reruns free.
**Acceptance criteria:**
- [ ] One command reproduces the report; failures are listed per question
- [ ] Results table in `reports/agent_eval.md` and the README
**Verification:** run twice (second run uses cache) · review failures
**Dependencies:** 17 · **Files:** `eval/questions.yaml`, `eval/run_agent_eval.py`, `reports/agent_eval.md`, `tests/test_eval.py` · **Scope:** Medium

### Task 19: React web app (Forecast, Replenishment, Why, Ask)
**In simple words:** a proper website to use everything, built with React.
**Description:** a fresh Vite + React + TypeScript app (Material UI + Recharts) with four pages — **Forecast** (chart with the P10–P90
band), **Replenishment** (reorder table with stock-out risk), **Why** (top drivers for a chosen shop, product and day), **Ask** (chat
with the tool trace shown). It calls the FastAPI endpoints from Tasks 13 and 17 (`/forecast`, `/replenish`, `/explain`, `/chat`);
the API gains any list endpoints the dropdowns need (stores, families) and CORS for the web origin. Layout and chart ideas come from
the old app, rebuilt cleanly; the old Create React App code is not copied.
**Acceptance criteria:**
- [ ] Each page works on real model outputs; invalid selections and API errors show a friendly message (not a blank screen)
- [ ] Typed API client (TypeScript types match the API's responses); loading and empty states handled
- [ ] `npm run build` succeeds; screenshots captured for the README
**Verification:** component tests with mocked API (Vitest + Testing Library) · `npm run build` · click through the app against the running API
**Dependencies:** 13, 17 · **Files:** `web/package.json`, `web/src/pages/*.tsx`, `web/src/api/client.ts`, `web/src/components/*.tsx`, `web/src/**/*.test.tsx` · **Scope:** Medium–Large (split into 19a API additions + 19b pages if it grows)

### Task 20: Model card and README
**In simple words:** the documents that explain the project honestly.
**Description:** model card (purpose, data, metrics, limits, what it must not be used for); README with architecture diagram,
results tables, how to reproduce, a "what is real vs assumed" section.
**Acceptance criteria:**
- [ ] Every number links to a report or MLflow run
- [ ] Limitations: sales ≠ demand, no prices/costs, observational promo analysis, 16-day horizon
**Verification:** a fresh clone follows the README and reproduces the headline numbers
**Dependencies:** 1–19 · **Files:** `README.md`, `reports/model_card.md` · **Scope:** Small–Medium

### Task 21: Demo video and resume bullets
**Description:** 3-minute script and recording; resume bullets using only verified numbers.
**Acceptance criteria:**
- [ ] Video shows data → forecast with range → reorder decision → assistant; link works in a private window
- [ ] Each resume number matches a report
**Verification:** spot-check 5 numbers against reports
**Dependencies:** 19, 20 · **Files:** `reports/video_script.md`, `reports/resume_bullets.md` · **Scope:** Small

---

## Later phase (outline only — start after Checkpoint 6)
- **L1 Day-by-day replay:** pretend the system ran for months — predict, reorder and count stock-outs daily, retrain weekly,
  raise drift alerts; compare with the naive policy over time.
- **L2 Live demo:** host the app and API online (free tier) and put the link on the resume.
- **L3 PySpark + Airflow:** move feature building to PySpark and schedule retraining with an Airflow DAG.

## Optional last module: shelf-photo detection (go/no-go)
- **V1 Dataset:** a public dense-shelf dataset subset (check its licence) + 100–150 own photos labelled by hand; split by
  *shelf/photo*, never leaking the same shelf into train and test. **Write the go/no-go thresholds before training**
  (proposal: own-photo test mAP50 ≥ 0.6 and count within ±15% on ≥ 70% of shelves — adjust first, then freeze).
- **V2 Training:** YOLO fine-tune on Colab (free GPU), tracked in MLflow; metrics and a failure gallery.
- **V3 Serving:** ONNX export, `/detect` endpoint, stock level = count ÷ expected capacity, honest write-up. If the gate fails,
  drop it from the resume.
- Never train on labels made by another model; never use `coco128`; never report scores from training images.

## Risks and Mitigations
| Risk | Impact | Mitigation |
|---|---|---|
| Hidden leakage (using recent sales for a 16-day-ahead forecast) | High | "Direct" design with lags ≥ 16 plus explicit no-future-information tests (Task 3) |
| Features computed across series (the old bug) | High | `groupby`-based features and a dedicated mix-up test |
| Dead/zero-heavy series distort metrics | Medium | Explicit rule (Task 2) and metrics shown with and without them |
| No prices, costs or inventory data | High | Assumptions written first, labelled "assumed", sensitivity table; never claim real savings |
| Sales are not true demand when items sell out | Medium | State it as a limitation; avoid claiming exact demand |
| Intervals poorly calibrated | Medium | Coverage check + conformal fix (Task 7) |
| Docker/WSL2 problems on Windows | Medium | Docker is installed; verify the daemon works at the start of Task 13 |
| LLM rate limits, hanging calls, model-name changes | Medium | Timeout + retries, cache, model names in `.env`, fake-LLM tests |
| Training time/memory on 3M rows | Low | LightGBM is fast; 23 GB RAM; downcast types; Parquet |
| Old React app is Create React App (no longer maintained) | Low | Fresh Vite + React + TypeScript app; reuse only the ideas (Task 19) |
| Web app and API drift apart | Low | Typed API client; component tests with mocked responses; the API's OpenAPI schema is the reference |
| Scope creep | Medium | Vertical slices, checkpoints, later/optional phases fenced off |

## Time estimate (honest)
About **26 focused days (~5 weeks)** for the core, longer than my earlier "3–4 weeks" estimate, because every step is explained
and tested (the React app is about a day more than a Streamlit page would have been). Later items add about 5–6 days (replay + live demo) plus PySpark/Airflow; the optional vision module adds 1–1.5 weeks.
Olist stays first priority; start this after the Olist core is done.

## Decisions (2026-11-22)
1. New project at `D:\retailsense-forecasting`, GitHub repo `retailsense-forecasting`; old folders kept as archive.
2. Replay simulation and live demo are **later**, not core. PySpark + Airflow later. Vision is an **optional last module**.
3. **UI is React** (fresh Vite + React + TypeScript app in `web/`), not Streamlit.
4. **Keys:** permission given to copy `GROQ_API_KEY` and `GOOGLE_API_KEY` (and the model-name settings) from
   `D:\MedicalReport_diagnosis\.env` into the new project's `.env` — done in Task 17, never printed, `.env` gitignored.
5. **Old folders** `D:\retail` (incl. the 12 GB zip) and `D:\Retail- sense` stay untouched.

## Open Questions
1. **Start date:** resolved 2026-12-03: the user asked to start; Task 1 is done.
