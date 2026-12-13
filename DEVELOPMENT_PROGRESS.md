# Development Progress — ML Dashboard

## Completed Stages
- **Stage 0:** Repository Cleanup, State Initialization & Clean Push — Removed all legacy project files and directories while preserving `.git/`, initialized `DEVELOPMENT_PROGRESS.md`, and verified clean Git repository state on `main`.
- **Stage 1:** Requirement Analysis & System Architecture — Inspected local environment, defined functional/non-functional requirements, designed the FastAPI + Scikit-learn/Pandas/NumPy/Joblib + Vanilla HTML/CSS/JS + Chart.js architecture, specified end-to-end data flows, established the Stage 0–8 roadmap, and documented edge cases and risk mitigations in `ARCHITECTURE.md`.
- **Stage 2:** Project Scaffolding & Environment Setup — Created `.gitignore`, `requirements.txt`, `.env.example`, modular `backend/` package (`core/`, `routes/`, `schemas/`, `ml/`, `services/`), and baseline `frontend/` shell with `.venv` setup and health/static verification.
- **Stage 3:** Dataset Upload, Parsing & Target Profiling — Implemented CSV/Excel validation and loading (`backend/ml/data_loader.py`), column profiling & target task analysis (`backend/ml/profiler.py`), dataset persistence (`backend/services/storage.py`, `backend/services/dataset_service.py`), REST routes (`backend/routes/upload.py`), interactive upload/preview/target-override UI (`frontend/`), and Stage 3 tests (`tests/test_upload_profiling.py`).
- **Stage 4:** Unified Preprocessing, Model Registry & Evaluation Core — Implemented leakage-free train/test splitting & `ColumnTransformer` builder (`backend/ml/preprocessing.py`), classification & regression model registries (`backend/ml/registry.py`), Single Model detailed vs. All Models summary evaluation engine (`backend/ml/evaluator.py`), sequential training & ranking orchestrator (`backend/ml/trainer.py`), single-row bundle inference (`backend/ml/inference.py`), Joblib artifact persistence (`backend/services/artifact_service.py`), schemas (`backend/schemas/training.py`), and comprehensive tests (`tests/test_ml_core.py`).
- **Stage 5:** Training & Inference APIs — Implemented training & inference schemas (`backend/schemas/training.py`, `backend/schemas/inference.py`), orchestration services (`backend/services/training_service.py`, `backend/services/inference_service.py`), FastAPI routes (`GET /api/models`, `GET /api/models/{model_id}`, `POST /api/train/single`, `POST /api/train/all`, `POST /api/predict` in `backend/routes/train.py` and `backend/routes/predict.py`), router registration in `backend/main.py`, `jsonable_encoder` validation-error fix in `backend/core/errors.py`, and API integration tests (`tests/test_training_inference_api.py`).

## Current Stage
Stage 5 completed; awaiting Stage 6.

## Pending Stages
- **Stage 6:** Frontend UI & Chart.js Visualizations
- **Stage 7:** End-to-End Testing & Edge-Case Hardening
- **Stage 8:** Documentation Finalization & Production Polish

## Implemented Features
- **Configuration, Logging & Uniform Errors (Stage 2 & 5):** Validated `Settings`, centralized logging, JSON-safe `ErrorResponse` handlers (`jsonable_encoder` for Pydantic v2 `ValueError` validation contexts), and `GET /health` + static serving.
- **CSV/Excel Upload, Profiling & Target Analysis (Stage 3):** Safe ingestion, `NaN`/`Inf` sanitization, last-column default target, `classification` vs. `regression` suggestion with manual override, and Stage 3 UI controls.
- **Leakage-Free Preprocessing, Model Registry, Evaluation & Joblib Persistence (Stage 4):** Split-first `ColumnTransformer` + estimator pipelines for 6 classification and 6 regression models, detailed vs. sequential summary evaluation, and `ArtifactService` (`bundle.joblib` + `metadata.json`).
- **Training, Artifact Lookup & Single-Row Inference APIs (Stage 5):**
  - `GET /api/models` (optional `task_type` filter returning model catalog).
  - `GET /api/models/{model_id}` (returns persisted `ModelArtifactMetadata` and `feature_schema`).
  - `POST /api/train/single` (trains selected model, persists artifact, returns `model_id`, `feature_schema`, detailed metrics & Chart.js payloads).
  - `POST /api/train/all` (trains all task-appropriate models sequentially, ranks & persists #1 best model as `best_model_id`, returns leaderboard & summary comparison chart data).
  - `POST /api/predict` (validates single-row features against persisted schema, executes `predict_from_bundle`, returns prediction and classification probabilities).

## Architecture Decisions
- **Service-Layer Delegation:** `routes/train.py` and `routes/predict.py` remain thin HTTP controllers delegating target/task validation, training, artifact saving, and bundle inference to `TrainingService` and `InferenceService` with zero duplicated ML logic.
- **Lightweight Metadata Inspection:** Added `ArtifactService.load_metadata(model_id)` for `GET /api/models/{model_id}` so the frontend can inspect `feature_schema` without deserializing the Joblib binary bundle.
- **JSON-Safe Validation Errors:** `backend/core/errors.py` uses `fastapi.encoders.jsonable_encoder` and `HTTP_422_UNPROCESSABLE_CONTENT` so Pydantic v2 custom `@field_validator` `ValueError` contexts serialize cleanly to JSON.

## Known Issues
- Legacy binary `.xls` files require `xlrd` (not in `requirements.txt`); `.xls` uploads return HTTP 400 (`unsupported_excel_engine`).
- `SVC(probability=True)` emits a `FutureWarning` in `scikit-learn 1.9.1` noting `probability` deprecation in 1.11.
- `fastapi.testclient.TestClient` logs a non-fatal `StarletteDeprecationWarning` with `httpx 0.29.0`.

## Test Results
- **Full `pytest` Run (`.\.venv\Scripts\python.exe -m pytest -v`):**
  - **18 passed, 0 failed** in `5.55s` (`5` API integration & edge-case tests in `tests/test_training_inference_api.py` + `6` in `tests/test_ml_core.py` + `7` in `tests/test_upload_profiling.py`).
- **Live `uvicorn` Full Stages 0–5 HTTP End-to-End Audit (`backend.main:app` on port `8017`):**
  - **Passed:** Health/static assets/JSON `404` -> Classification `.csv` flow (upload -> target -> `/api/models` -> `/api/train/single` -> `/api/models/{id}` -> `/api/predict` with `None`, unseen category, & extra key -> `/api/train/all` -> `/api/predict` on `best_model_id`) -> Regression `.xlsx` flow (upload -> manual override check -> target -> `/api/models` -> `/api/train/single` -> `/api/models/{id}` -> `/api/predict` -> `/api/train/all` -> `/api/predict` on `best_model_id`) -> 7 negative JSON `ErrorResponse` checks (`dataset_not_found`, `model_not_found`, `invalid_model_key`, `invalid_task_override`, `validation_error` x2, `invalid_feature_value`) (`FULL_AUDIT_OK`). Temporary datasets and artifacts cleaned up afterwards.
- **Stage 6 Browser Chart.js E2E Checks:** Not executed (frontend training/charting/inference UI scheduled for Stage 6).

## Important Files and Modules
- `backend/schemas/training.py` & `backend/schemas/inference.py` — Stage 5 API request/response contracts (`ModelsListResponse`, `SingleTrainRequest`/`Response`, `AllModelsTrainRequest`/`Response`, `PredictRequest`/`Response`).
- `backend/services/training_service.py` & `backend/services/inference_service.py` — Orchestration services for model catalog, training, metadata lookup, and prediction.
- `backend/services/artifact_service.py` — Added `load_metadata(model_id)`.
- `backend/routes/train.py`, `backend/routes/predict.py`, `backend/main.py` — Stage 5 REST endpoints and router registration.
- `backend/core/errors.py` — `jsonable_encoder` fix for Pydantic v2 validation errors.
- `tests/test_training_inference_api.py` — Stage 5 HTTP API integration test suite.

## Next Recommended Action
User commits and pushes Stage 5 changes, then proceed to **Stage 6: Frontend UI & Chart.js Visualizations**.
