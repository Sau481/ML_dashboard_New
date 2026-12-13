# Development Progress — ML Dashboard

## Completed Stages
- **Stage 0:** Repository Cleanup, State Initialization & Clean Push — Removed all legacy project files and directories while preserving `.git/`, initialized `DEVELOPMENT_PROGRESS.md`, and verified clean Git repository state on `main`.
- **Stage 1:** Requirement Analysis & System Architecture — Inspected local environment, defined functional/non-functional requirements, designed the FastAPI + Scikit-learn/Pandas/NumPy/Joblib + Vanilla HTML/CSS/JS + Chart.js architecture, specified end-to-end data flows, established the Stage 0–8 roadmap, and documented edge cases and risk mitigations in `ARCHITECTURE.md`.
- **Stage 2:** Project Scaffolding & Environment Setup — Created `.gitignore`, `requirements.txt`, `.env.example`, modular `backend/` package (`core/`, `routes/`, `schemas/`, `ml/`, `services/`), and baseline `frontend/` shell with `.venv` setup and health/static verification.
- **Stage 3:** Dataset Upload, Parsing & Target Profiling — Implemented CSV/Excel validation and loading (`backend/ml/data_loader.py`), column profiling & target task analysis (`backend/ml/profiler.py`), dataset disk persistence (`backend/services/storage.py`), dataset orchestration (`backend/services/dataset_service.py`), Pydantic contracts (`backend/schemas/dataset.py`), REST routes (`POST /api/datasets/upload`, `POST /api/datasets/{dataset_id}/target`), interactive upload/preview/target-override UI (`frontend/`), and automated tests (`tests/test_upload_profiling.py`).

## Current Stage
Stage 3 completed; awaiting Stage 4.

## Pending Stages
- **Stage 4:** Unified Preprocessing, Model Registry & Evaluation Core
- **Stage 5:** Training & Inference APIs
- **Stage 6:** Frontend UI & Chart.js Visualizations
- **Stage 7:** End-to-End Testing & Edge-Case Hardening
- **Stage 8:** Documentation Finalization & Production Polish

## Implemented Features
- **Configuration, Logging & Uniform Errors (Stage 2):** Validated `Settings` (`backend/core/config.py`), logging (`backend/core/logging.py`), JSON `ErrorResponse` handlers (`backend/core/errors.py`), and `GET /health` + static asset mounts (`backend/main.py`).
- **CSV & Excel Upload + Validation (Stage 3):** Supports `.csv` (UTF-8-sig / UTF-8 / latin-1 fallback) and `.xlsx` (`.xls` reports clear engine message if `xlrd` is absent), enforces `Settings.max_upload_mb`, strips empty rows/columns, normalizes headers, and sanitizes `NaN`/`Inf` values for safe JSON serialization.
- **Column Profiling & Default Last-Column Target (Stage 3):** Computes semantic types (`numeric`, `categorical`, `boolean`, `datetime`), missing counts/percentages, unique counts, sample values, and 10-row previews, automatically selecting `columns[-1]` as `default_target`.
- **Automatic Task Suggestion & Manual Override (Stage 3):** Analyzes target columns to suggest `classification` vs. `regression`, surfaces missing/single-class/high-cardinality/ambiguous low-cardinality numeric warnings, and supports validated manual overrides via `POST /api/datasets/{dataset_id}/target`.
- **Frontend Upload & Target Profiling UI (Stage 3):** Drag-and-drop/file picker, KPI summary, Column Profiles table, Sample Preview table, Target dropdown defaulting to the last column, suggested task badge, manual Classification/Regression toggle, and target warning callouts.

## Architecture Decisions
- **Backend Stack:** Python (3.11.9) with FastAPI, Uvicorn, Pydantic v2, Pandas, NumPy, Scikit-learn, Joblib, and OpenPyXL.
- **Frontend Stack:** Semantic HTML5, CSS3, and Vanilla ES6+ JavaScript with Chart.js (`ChartRegistry` in `frontend/js/charts.js`).
- **Dataset Persistence Format:** Persist validated `DataFrame`s as `.pkl` alongside `.meta.json` under `uploads/` keyed by validated 16-char hex `dataset_id` to preserve exact dtypes without extra serialization dependencies.
- **Numeric Classification Heuristic:** Numeric targets are suggested as `classification` only when integer-valued, low-cardinality (`<= 15`), non-unique (`unique_count < non_null_count`), and `unique_ratio <= 0.5` (preventing small all-unique numeric columns from being misclassified as classification), while still permitting manual overrides where valid.
- **REST Dataset Endpoints:** Exposed `POST /api/datasets/upload` and `POST /api/datasets/{dataset_id}/target` (reconciled in `ARCHITECTURE.md`).

## Known Issues
- Legacy binary `.xls` files require `xlrd` (not included in `requirements.txt`); uploading `.xls` currently returns a structured HTTP 400 (`unsupported_excel_engine`) directing users to `.xlsx` or `.csv`.
- `fastapi.testclient.TestClient` logs a non-fatal `StarletteDeprecationWarning` with `httpx 0.29.0` / `starlette 1.10.0`.

## Test Results
- **Stage 3 Automated `pytest` Suite (`.\.venv\Scripts\python.exe -m pytest -v`):**
  - **7 passed, 0 failed** in `2.00s`:
    - `test_upload_csv_profiles_and_defaults_to_last_column` — PASSED
    - `test_upload_xlsx_and_regression_suggestion` — PASSED
    - `test_target_change_and_manual_override` — PASSED
    - `test_invalid_task_override_rejected` — PASSED
    - `test_target_warnings_for_missing_and_single_class` — PASSED
    - `test_upload_error_cases` — PASSED
    - `test_target_endpoint_missing_dataset_and_invalid_column` — PASSED
- **Live `uvicorn` Verification (`backend.main:app` on port `8012`):**
  - **Passed:** `POST /api/datasets/upload` (`200`, `default_target='target'`, `suggested_task='classification'`) and `POST /api/datasets/{dataset_id}/target` (`200`, `f1` -> `suggested_task='regression'`); temporary upload files cleaned up afterwards.
- **Browser Interactive E2E UI Test:** Not executed in Stage 3 (verified via DOM/JS inspection and HTTP API checks; full browser verification scheduled for Stage 6/7).

## Important Files and Modules
- `backend/schemas/dataset.py` — `ColumnProfile`, `TargetAnalysis`, `DatasetUploadResponse`, `TargetAnalyzeRequest`.
- `backend/ml/data_loader.py` — CSV/Excel validation, parsing, header normalization, and JSON sanitization.
- `backend/ml/profiler.py` — Column profiling and target task suggestion/override validation.
- `backend/services/storage.py` & `backend/services/dataset_service.py` — Dataset persistence and ingestion/profiling orchestration.
- `backend/routes/upload.py` & `backend/main.py` — `/api/datasets/upload` and `/api/datasets/{dataset_id}/target` routes.
- `frontend/index.html`, `frontend/css/styles.css`, `frontend/js/main.js` — Upload, preview, target selection, and task override UI.
- `tests/test_upload_profiling.py` — Stage 3 unit/integration test suite.

## Next Recommended Action
User commits and pushes Stage 3 changes, then proceed to **Stage 4: Unified Preprocessing, Model Registry & Evaluation Core**.
