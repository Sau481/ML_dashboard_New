# Development Progress — ML Dashboard

## Completed Stages
- **Stage 0:** Repository Cleanup, State Initialization & Clean Push — Removed all legacy project files and directories while preserving `.git/`, initialized `DEVELOPMENT_PROGRESS.md`, and verified clean Git repository state on `main`.
- **Stage 1:** Requirement Analysis & System Architecture — Inspected local environment, defined functional/non-functional requirements, designed the FastAPI + Scikit-learn/Pandas/NumPy/Joblib + Vanilla HTML/CSS/JS + Chart.js architecture, specified end-to-end data flows, established the Stage 0–8 roadmap, and documented edge cases and risk mitigations in `ARCHITECTURE.md`.
- **Stage 2:** Project Scaffolding & Environment Setup — Created `.gitignore`, `requirements.txt`, `.env.example`, modular `backend/` package (`core/`, `routes/`, `schemas/`, `ml/`, `services/`), and baseline `frontend/` shell with `.venv` setup and health/static verification.
- **Stage 3:** Dataset Upload, Parsing & Target Profiling — Implemented CSV/Excel validation and loading (`backend/ml/data_loader.py`), column profiling & target task analysis (`backend/ml/profiler.py`), dataset persistence (`backend/services/storage.py`, `backend/services/dataset_service.py`), REST routes (`backend/routes/upload.py`), interactive upload/preview/target-override UI (`frontend/`), and Stage 3 tests (`tests/test_upload_profiling.py`).
- **Stage 4:** Unified Preprocessing, Model Registry & Evaluation Core — Implemented leakage-free train/test splitting & `ColumnTransformer` builder (`backend/ml/preprocessing.py`), classification & regression model registries (`backend/ml/registry.py`), Single Model detailed vs. All Models summary evaluation engine (`backend/ml/evaluator.py`), sequential training & ranking orchestrator (`backend/ml/trainer.py`), single-row bundle inference (`backend/ml/inference.py`), Joblib artifact persistence (`backend/services/artifact_service.py`), schemas (`backend/schemas/training.py`), and comprehensive tests (`tests/test_ml_core.py`).

## Current Stage
Stage 4 completed; awaiting Stage 5.

## Pending Stages
- **Stage 5:** Training & Inference APIs
- **Stage 6:** Frontend UI & Chart.js Visualizations
- **Stage 7:** End-to-End Testing & Edge-Case Hardening
- **Stage 8:** Documentation Finalization & Production Polish

## Implemented Features
- **Configuration, Logging & Uniform Errors (Stage 2):** Validated `Settings`, centralized logging, uniform JSON `ErrorResponse` handlers, and `GET /health` + static serving.
- **CSV/Excel Upload, Profiling & Target Analysis (Stage 3):** Safe ingestion, `NaN`/`Inf` sanitization, last-column default target, `classification` vs. `regression` suggestion with manual override, and Stage 3 UI controls.
- **Leakage-Free Preprocessing & Feature Schema (Stage 4):** Target null dropping, `train_test_split` prior to fitting any transformers (stratified with automatic random fallback on sparse classes), training-only constant/all-missing/ID-like/datetime column filtering, numeric `±inf` sanitization + median imputation + scaling, categorical/boolean most-frequent imputation + `OneHotEncoder(handle_unknown="infrequent_if_exist")`, `LabelEncoder` target encoding/decoding, and `FeatureSpec` extraction from `X_train` only.
- **Model Registry (Stage 4):** 6 classification models (`logistic_regression`, `random_forest`, `gradient_boosting`, `svc`, `knn`, `decision_tree`) and 6 regression models (`linear_regression`, `ridge`, `random_forest`, `gradient_boosting`, `svr`, `decision_tree`) wrapped in unified Scikit-learn `Pipeline`s.
- **Single Model & All Models Evaluation Core (Stage 4):** Single Model computes detailed metrics + Chart.js payloads (confusion matrix, per-class metrics, binary ROC curve, feature importance for classification; R²/RMSE/MAE/MSE/MAPE, actual-vs-predicted, residuals, residual histogram, feature importance for regression). All Models trains sequentially on a shared split, isolates per-model failures, ranks successful models (`f1_weighted` / `r2`), picks the #1 model, and generates concise summary leaderboard & comparison chart data.
- **Joblib Artifact Persistence & Bundle Inference (Stage 4):** Saves and reloads `bundle.joblib` + `metadata.json` under `artifacts/{model_id}/` and runs schema-validated single-row predictions with missing-value imputation and unseen-category handling.

## Architecture Decisions
- **Split-First Zero Leakage:** `train_test_split` executes before feature filtering, schema extraction, or `ColumnTransformer` fitting so test samples never influence statistics, encoders, or scaling.
- **Consistent Classification Label Encoding:** All classification targets use `LabelEncoder` so any string/boolean/non-contiguous integer labels map cleanly to `0..K-1` for estimators and decode back via `inverse_transform`.
- **Sequential All-Models Error Isolation:** `run_all_models` wraps each estimator fit/eval in `try/except`, capturing failed entries in the leaderboard while ranking successful models and failing only if zero models succeed.
- **Artifact Persistence Separation:** Dedicated `backend/services/artifact_service.py` manages `artifacts/{model_id}/` (`bundle.joblib` + `metadata.json`) separately from `backend/services/storage.py` dataset storage (reconciled in `ARCHITECTURE.md`).

## Known Issues
- Legacy binary `.xls` files require `xlrd` (not in `requirements.txt`); `.xls` uploads return HTTP 400 (`unsupported_excel_engine`).
- `SVC(probability=True)` emits a `FutureWarning` in `scikit-learn 1.9.1` noting `probability` deprecation in 1.11 (`CalibratedClassifierCV` replacement planned if upgrading beyond 1.9).
- `fastapi.testclient.TestClient` logs a non-fatal `StarletteDeprecationWarning` with `httpx 0.29.0`.

## Test Results
- **Full `pytest` Run (`.\.venv\Scripts\python.exe -m pytest -v`):**
  - **13 passed, 0 failed** in `5.10s` (`6` new tests in `tests/test_ml_core.py` + `7` existing tests in `tests/test_upload_profiling.py`).
- **ML Core End-to-End Smoke Verification (`run_all_models` + `run_single_model` + `ArtifactService` + `predict_from_bundle`):**
  - **Passed:** Executed all 6 classification models (`best='decision_tree'`), all 6 regression models (`best='gradient_boosting'`), single regression evaluation (`random_forest`), `.joblib` save/reload, and single-row prediction (`reloaded_pred='no'`).
- **Stage 5 API & Stage 6 Browser E2E Checks:** Not executed (scheduled for Stages 5–7).

## Important Files and Modules
- `backend/schemas/training.py` — `FeatureSpec`, `ModelInfo`, `SingleModelEvaluation`, `LeaderboardEntry`, `AllModelsComparisonResult`, `ModelArtifactMetadata`.
- `backend/ml/preprocessing.py` — `PreparedSplit`, `prepare_train_test_data`, `build_preprocessor`.
- `backend/ml/registry.py` — Classification & regression registries, `list_models`, `get_model_spec`, `build_model_pipeline`.
- `backend/ml/evaluator.py` — `evaluate_single_model`, `evaluate_summary_metrics`, `extract_feature_importances`.
- `backend/ml/trainer.py` — `run_single_model`, `run_all_models`.
- `backend/ml/inference.py` — `predict_from_bundle`.
- `backend/services/artifact_service.py` — `ArtifactService` (`save_artifact`, `load_artifact`).
- `tests/test_ml_core.py` — Stage 4 automated verification suite.

## Next Recommended Action
User commits and pushes Stage 4 changes, then proceed to **Stage 5: Training & Inference APIs**.
