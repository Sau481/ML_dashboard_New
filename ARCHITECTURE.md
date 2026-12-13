# ML Dashboard — System Architecture & Requirements

## 1. Overview & Product Vision
**ML Dashboard** is a local-first, no-code machine learning web application that closes the gap between raw tabular data and trained predictive models without requiring the user to write code. Users upload a CSV or Excel dataset, inspect automated column profiling, confirm or change the target column (defaulting to the last column) and task type (automatically suggested as classification or regression with manual override), train either a **Single Model** (with detailed diagnostics and charts) or **All Models** sequentially (with ranking, automatic best-model selection, and summary comparison charts), and execute **custom single-row inference** against the active trained pipeline.

---

## 2. Technology Stack

| Layer | Technologies | Rationale |
|---|---|---|
| **Backend API** | Python 3.11+, FastAPI, Uvicorn, Pydantic v2 | Clean async/sync route handling, automatic OpenAPI docs, strict schema validation, native static file serving. |
| **Data & ML Core** | Pandas, NumPy, Scikit-learn, Joblib, OpenPyXL (`xlrd` optional for legacy `.xls`) | Industry-standard tabular processing, leakage-free `Pipeline` + `ColumnTransformer`, deterministic model serialization. |
| **Frontend UI** | Semantic HTML5, Vanilla CSS3, Vanilla ES6+ JavaScript | Zero build-step complexity, direct DOM control, fast load times, easy maintenance. |
| **Visualizations** | Chart.js (v4.x) | Lightweight, responsive canvas charts for confusion/class bars, ROC curves, actual-vs-predicted scatter, residuals, feature importance, and model comparisons. |

---

## 3. Functional & Non-Functional Requirements

### 3.1 Functional Requirements
- **FR-1 — Dataset Upload & Parsing:** Accept `.csv`, `.xlsx`, and `.xls` files via drag-and-drop or file picker. Parse into a Pandas `DataFrame`, assign a `dataset_id`, persist raw upload metadata/file for the session, and return dataset dimensions and preview rows.
- **FR-2 — Column Profiling & Target Selection:** Compute per-column profiles (name, inferred dtype/semantic role, null count and percentage, unique count, sample values, summary statistics for numeric columns). Populate the Target Column selector **defaulting to the last column** while allowing explicit user selection of any column.
- **FR-3 — Automatic Task Suggestion & Manual Override:** Analyze the selected target column (on initial upload for the default last column and dynamically whenever the user changes the target column). Return the suggested task (`classification` or `regression`), rationale/warnings, and allow explicit manual override by the user where structurally valid.
- **FR-4 — Unified Preprocessing Pipeline:** Build a Scikit-learn `Pipeline` with `ColumnTransformer` fitted exclusively on the training split (`train_test_split` before any imputation/scaling/encoding). Persist the complete fitted pipeline, target encoder (if classification), and feature input schema via Joblib.
- **FR-5 — Single Model Training Mode:** Allow the user to pick one model from the task-specific registry, train it on the split data, compute granular evaluation metrics and Chart.js-ready chart payloads, and set it as the active model for custom inference.
- **FR-6 — All Models Sequential Training Mode:** Train all applicable models sequentially on the identical train/test split, isolate per-model failures, rank successful models by primary metric, automatically persist and activate the top-ranked model for custom inference, and return summary leaderboard metrics and comparison chart payloads (intentionally less granular than Single Model mode).
- **FR-7 — Custom Single-Row Inference:** Render a dynamic form matching the active model's training feature schema, validate user inputs, run the persisted Joblib pipeline (`predict` and `predict_proba` when available), and display the predicted output (decoded back to original label for classification) plus confidence scores.

### 3.2 Non-Functional Requirements
- **NFR-1 — Zero Data Leakage:** Train/test splitting must always occur before fitting imputers, scalers, encoders, or models. Inference must pass raw feature dictionaries through the saved `Pipeline`.
- **NFR-2 — Strict Input Validation:** All API inputs (uploads, target selection, task overrides, training configuration, inference rows) validated via FastAPI + Pydantic schemas with clear HTTP 4xx errors.
- **NFR-3 — Graceful Error Handling:** Structured JSON error payloads (`error_code`, `message`, `details`) mapped to clear frontend feedback; single-model exceptions in All Models mode must not crash the batch.
- **NFR-4 — Modular Separation of Concerns:** Separate HTTP routing, Pydantic contracts, ML pipeline/evaluation logic, artifact storage, and frontend UI/charts/API modules.
- **NFR-5 — Client & Server Resource Stability:** Sequential execution in All Models mode to bound memory/CPU spikes; strict Chart.js instance destruction before re-rendering to prevent canvas reuse errors and memory leaks.

---

## 4. High-Level System Architecture

```text
+-------------------------------------------------------------------------+
|                        Browser Client (Vanilla JS)                      |
|  [Upload & Preview] -> [Target & Task Override] -> [Train Mode Toggle]  |
|        |                        |                       |               |
|  [Single Model Detail + Charts] | [All Models Leaderboard + Comparison] |
|                                 |                                       |
|                   [Dynamic Single-Row Inference Form]                   |
+---------------------------------+---------------------------------------+
                                  | HTTP / JSON (multipart for upload)
                                  v
+-------------------------------------------------------------------------+
|                         FastAPI Application Layer                       |
|  - /health, /api/health                 (routes/health.py)              |
|  - /api/datasets/upload                 (routes/upload.py)              |
|  - /api/datasets/{dataset_id}/target    (routes/upload.py)              |
|  - /api/models, /api/models/{model_id}  (routes/train.py)               |
|  - /api/train/single                    (routes/train.py)               |
|  - /api/train/all                       (routes/train.py)               |
|  - /api/predict                         (routes/predict.py)             |
+---------------------------------+---------------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------------+
|                        Core ML & Persistence Layer                      |
|  [data_loader.py]  -> CSV/Excel validation, encoding fallback, cleaning |
|  [profiler.py]     -> Column stats, ID detection, task type heuristic   |
|  [preprocessing.py]-> Leakage-free split, ColumnTransformer builder     |
|  [registry.py]     -> Classification & Regression model definitions     |
|  [trainer.py]      -> Single & Sequential All-Model orchestration       |
|  [evaluator.py]    -> Detailed (Single) vs. Summary (All) metrics/plots |
|  [inference.py]    -> Schema validation & Joblib pipeline prediction    |
|  [storage.py]      -> Dataset & Joblib artifact management on disk      |
+---------------------------------+---------------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------------+
|                    Local Runtime Storage (Git-Ignored)                  |
|  uploads/{dataset_id}.parquet (or .pkl/.csv)  |  artifacts/{model_id}/  |
+-------------------------------------------------------------------------+
```

---

## 5. Module Responsibilities

### 5.1 Backend (`backend/`)
- **`main.py`**: Initializes FastAPI app, loads settings, configures logging, registers global exception handlers, mounts static frontend assets (`/css`, `/js`, `/`), and registers routers (`health`, and `/api/*` routers in upcoming stages).
- **`core/config.py`**: Centralizes validated environment settings (`pydantic-settings`) including upload/artifact directories, max upload size, host/port, and `ensure_runtime_dirs()`.
- **`core/logging.py`**: Configures uniform timestamped console logging under the `ml_dashboard` logger namespace.
- **`core/errors.py`**: Defines standard `ErrorResponse` JSON schema, `AppError`, and global FastAPI exception handlers (`AppError`, HTTP errors, validation errors, unexpected exceptions).
- **`schemas/`** (`dataset.py`, `training.py`, `inference.py`): Pydantic request/response models defining strict contracts between backend and frontend.
- **`ml/data_loader.py`**: Reads CSV (UTF-8 with `latin-1` fallback) and Excel (`.xlsx`/`.xls`), validates non-empty frames, strips whitespace from headers, deduplicates duplicate column names safely.
- **`ml/profiler.py`**: Generates dataset summary, per-column profiles, ID-like column detection, and target column analysis (`suggest_task_type`, class counts, warnings, override feasibility).
- **`ml/preprocessing.py`**: Drops rows with missing target values (reporting count), excludes detected non-predictive ID columns (or user-excluded columns), performs leakage-free `train_test_split` (stratified for classification when class counts allow), and constructs the `ColumnTransformer` (numeric: median imputer + `StandardScaler`; categorical: most-frequent imputer + `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`).
- **`ml/registry.py`**: Defines curated, reliable Scikit-learn estimators for:
  - **Classification:** Logistic Regression, Random Forest Classifier, Gradient Boosting Classifier, Support Vector Classifier (`probability=True`), K-Nearest Neighbors Classifier, Decision Tree Classifier.
  - **Regression:** Linear Regression, Ridge Regression, Random Forest Regressor, Gradient Boosting Regressor, Support Vector Regressor, Decision Tree Regressor.
- **`ml/evaluator.py`**:
  - *Single Model Evaluator:* Computes full classification metrics (Accuracy, Precision/Recall/F1 macro & weighted, ROC-AUC when supported, confusion matrix, per-class report, ROC curve points, feature importance/coefficients) or full regression metrics (R², RMSE, MAE, MAPE with zero-guard, actual-vs-predicted points, residual points, residual histogram bins, feature importance/coefficients).
  - *All Models Summary Evaluator:* Computes concise comparison metrics (Classification: Accuracy, F1-weighted, Precision-weighted, Recall-weighted, Train Time; Regression: R², RMSE, MAE, Train Time) suitable for leaderboard ranking and comparison bar charts.
- **`ml/trainer.py`**: Orchestrates `train_single_model` and `train_all_models` (sequential loop using the exact same split, catching per-model exceptions, ranking by primary metric — `f1_weighted` for classification, `r2` for regression — and persisting the active/best Joblib bundle).
- **`ml/inference.py`**: Loads the active Joblib bundle (`pipeline`, `label_encoder`, `feature_schema`, `task_type`, `target_column`), validates/coerces single-row inputs, executes prediction + probability extraction, and formats the response.
- **`services/storage.py`**: Manages dataset storage (`.pkl` + `.meta.json`) under `uploads/` with validated `dataset_id`.
- **`services/artifact_service.py`**: Manages Joblib model bundle persistence (`bundle.joblib` + `metadata.json`) under `artifacts/` with validated `model_id`.
- **`services/dataset_service.py`**: Orchestrates dataset upload ingestion, column profiling, and target analysis between `ml/` modules and `storage.py`.
- **`services/training_service.py`**: Orchestrates model listing, Single Model / All Models training, target/task compatibility validation, and Joblib artifact persistence/lookup.
- **`services/inference_service.py`**: Loads persisted Joblib model bundles via `artifact_service.py` and runs custom single-row prediction via `ml/inference.py`.
- **`routes/`**: Thin HTTP controllers (`health.py`, `upload.py`, `train.py`, `predict.py`) delegating business logic to `ml/` and `services/`.

### 5.2 Frontend (`frontend/`)
- **`index.html`**: Full-width 6-workspace developer-platform shell (`Overview`, `Dataset`, `Configure & Train`, `Model Results`, `Model Comparison`, `Predictions`) with persistent sidebar, topbar, health badge, and light/dark theme toggle.
- **`css/tokens.css` & `css/styles.css`**: Light/dark CSS custom properties, 1px hairline borders, monospace tabular numerics, global `[hidden] { display: none !important; }` visibility guard, fluid grid layout, and responsive mobile drawer.
- **`js/state.js`**: Centralized `StateStore` preserving dataset profiles, target/task state, trained results, active model, real in-session `activityLog`, and `localStorage` theme across workspace transitions.
- **`js/router.js`**: Hash-based `WorkspaceRouter` (`#overview`, `#dataset`, `#train`, `#results`, `#comparison`, `#predictions`) strictly isolating active workspace visibility and falling back unknown hashes to `#overview`.
- **`js/api.js`**: Centralized `fetch` wrapper (`ApiClient`) handling health checks, multipart dataset uploads, target analysis, model catalog, Single/All training, artifact metadata lookup, and custom prediction with uniform error extraction.
- **`js/charts.js`**: Theme-aware Chart.js controller (`ChartRegistry`) reading active Light/Dark CSS tokens via `getComputedStyle`, destroying prior instances on re-render/mode-switch, and rendering per-class metrics, ROC curves (`y = x`), feature importances, actual-vs-predicted (`y = x`), residuals (`y = 0`), residual histograms, All Models primary & duration (`training_time_sec`) bars, and prediction probabilities.
- **`js/workspaces.js`**: View controllers (`WorkspaceViews`) for Workspaces 3 (`Configure & Train`), 4 (`Model Results` — Single Model only), 5 (`Model Comparison` — All Models only), and 6 (`Predictions` — dynamic schema form, model source switcher, probability bars).
- **`js/main.js`**: Application bootstrap and UI controllers for Health, Theme toggle + chart re-render, Sidebar/Overview sync, and Workspace 2 (`Dataset` upload, KPI strip, target/task selection, Column Profiling & Sample Data Preview tabs).

---

## 6. End-to-End Request & Data Flows

### Flow A: Upload & Target Profiling
1. User uploads `.csv` / `.xlsx` / `.xls` via `POST /api/datasets/upload`.
2. Backend validates extension & size, parses into a `DataFrame`, persists dataset under `dataset_id`, profiles all columns, and selects `columns[-1]` (last column) as `default_target`.
3. Backend runs target analysis on `default_target` and returns `dataset_id`, preview rows, column profiles, `default_target`, and `target_analysis` (`suggested_task`, `selected_task`, `suggestion_reason`, `warnings`, override feasibility).
4. Frontend populates preview table, sets Target dropdown to the last column, displays suggested task badge, and exposes manual override (`classification` / `regression`).

### Flow B: Target Change / Manual Task Override
1. When the user changes the Target dropdown or toggles task override, frontend calls `POST /api/datasets/{dataset_id}/target` with `{ target_column, task_type_override }`.
2. Backend inspects the newly selected column and returns updated `suggested_task`, target summary/class counts, and warnings (e.g., missing target rows, ID-like target, low-cardinality numeric ambiguity).
3. User may accept the suggestion or toggle the manual task override (subject to compatibility checks, e.g., blocking `regression` on non-numeric string targets).

### Flow C: Single Model Training
1. User selects **Single Model Mode**, picks a model key (e.g., `random_forest`), and submits `POST /api/train/single` with `{ dataset_id, target_column, task_type, model_key, test_size }`.
2. Backend drops missing-target rows, splits train/test, fits the `Pipeline(ColumnTransformer + Estimator)` on train only, evaluates detailed metrics and chart payloads on test, saves the Joblib bundle as the active model (`model_id`), and returns detailed metrics + charts + `feature_schema`.
3. Frontend renders KPI cards, granular Chart.js visualizations (e.g., Confusion Matrix / ROC / Feature Importance for classification; Actual vs. Predicted / Residuals / Feature Importance for regression), and unlocks the Inference form.

### Flow D: All Models Sequential Training
1. User selects **All Models Mode** and submits `POST /api/train/all` with `{ dataset_id, target_column, task_type, test_size }`.
2. Backend performs one shared train/test split, iterates sequentially through every estimator in `registry.py` for `task_type`, builds and fits a fresh `Pipeline` per estimator, records summary metrics + duration (or error string on failure), ranks successful models, persists the top-ranked model's Joblib bundle as `best_model_id`, and returns the leaderboard, best model summary, and comparison chart payload.
3. Frontend destroys any stale Single Model charts, renders the ranked leaderboard table (highlighting the best model and showing any failed model notices) + summary comparison Chart.js graph, and unlocks the Inference form wired to the best model.

### Flow E: Custom Single-Row Inference
1. Frontend renders typed form inputs using `feature_schema` from the active trained model (`Single` or `All` best model).
2. User fills values and submits `POST /api/predict` with `{ model_id, features: { ... } }`.
3. Backend loads the Joblib bundle, validates/coerces fields, transforms the single-row `DataFrame` through the saved `Pipeline`, computes prediction (and `predict_proba` if classification), and returns the prediction and probabilities.

---

## 7. Proposed Repository Structure

```text
ML_dashboard_New/
├── ARCHITECTURE.md
├── DEVELOPMENT_PROGRESS.md
├── README.md                    (Stage 8)
├── .gitignore                   (Stage 2)
├── .env.example                 (Stage 2)
├── requirements.txt             (Stage 2)
├── backend/
│   ├── __init__.py
│   ├── main.py
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── logging.py
│   │   └── errors.py
│   ├── routes/
│   │   ├── __init__.py
│   │   ├── health.py
│   │   ├── upload.py
│   │   ├── train.py
│   │   └── predict.py
│   ├── schemas/
│   │   ├── __init__.py
│   │   ├── dataset.py
│   │   ├── training.py
│   │   └── inference.py
│   ├── ml/
│   │   ├── __init__.py
│   │   ├── data_loader.py
│   │   ├── profiler.py
│   │   ├── preprocessing.py
│   │   ├── registry.py
│   │   ├── evaluator.py
│   │   ├── trainer.py
│   │   └── inference.py
│   └── services/
│       ├── __init__.py
│       ├── storage.py
│       ├── dataset_service.py
│       ├── artifact_service.py
│       ├── training_service.py
│       └── inference_service.py
├── frontend/
│   ├── index.html
│   ├── css/
│   │   ├── tokens.css
│   │   └── styles.css
│   └── js/
│       ├── state.js
│       ├── router.js
│       ├── api.js
│       ├── charts.js
│       ├── workspaces.js
│       └── main.js
├── tests/
│   ├── test_upload_profiling.py
│   ├── test_ml_core.py
│   └── test_training_inference_api.py
├── uploads/                     (Runtime, git-ignored)
└── artifacts/                   (Runtime, git-ignored)
```

---

## 8. Multi-Stage Development Roadmap (Stages 0–10)

| Stage | Name | Scope & Deliverables | Dependencies | Acceptance Criteria |
|---|---|---|---|---|
| **Stage 0** | Repository Cleanup & Initialization | Wipe legacy repo files while keeping `.git/`, initialize `DEVELOPMENT_PROGRESS.md`, push clean baseline. | None | Clean root with `.git/` and `DEVELOPMENT_PROGRESS.md` pushed to `origin/main`. *(Completed)* |
| **Stage 1** | Requirement Analysis & System Architecture | Inspect environment, define FR/NFRs, architecture, data flows, roadmap, edge cases; write `ARCHITECTURE.md` and update `DEVELOPMENT_PROGRESS.md`. | Stage 0 | `ARCHITECTURE.md` & `DEVELOPMENT_PROGRESS.md` complete, aligned with FastAPI + HTML/CSS/JS + Chart.js + Scikit-learn. *(Completed)* |
| **Stage 2** | Project Scaffolding & Environment Setup | Create `.venv`, `requirements.txt`, `.gitignore`, `.env.example`, FastAPI skeleton (`main.py`, `core/config.py`, `core/logging.py`, `core/errors.py`, `routes/health.py`), static frontend shell (`index.html`, `css/styles.css`, `js/main.js`, `js/charts.js`). | Stage 1 | App starts via `uvicorn`, `/health` returns 200, frontend shell loads cleanly in browser. *(Completed)* |
| **Stage 3** | Dataset Upload, Parsing & Target Profiling | Implement `data_loader.py`, `profiler.py`, `storage.py`, `dataset_service.py`, `schemas/dataset.py`, `routes/upload.py`, and frontend upload/preview/target-override UI. | Stage 2 | CSV/Excel uploads return profiles, preview, last-column default target, task suggestion, and handle malformed/empty files gracefully. *(Completed)* |
| **Stage 4** | Unified Preprocessing, Model Registry & Evaluation Core | Implement `preprocessing.py`, `registry.py`, `evaluator.py`, `trainer.py`, `inference.py`, `schemas/training.py`, and `services/artifact_service.py` (Joblib save/load). | Stage 3 | Leakage-free split + `ColumnTransformer` works across mixed types; classification & regression metrics verified via unit tests. *(Completed)* |
| **Stage 5** | Training & Inference APIs | Implement `schemas/inference.py`, `services/training_service.py`, `services/inference_service.py`, `routes/train.py`, `routes/predict.py` (`/api/models`, `/api/models/{model_id}`, `/api/train/single`, `/api/train/all`, `/api/predict`). | Stage 4 | Single Model returns detailed metrics/charts; All Models ranks models, isolates failures, persists best model; `/api/predict` runs saved pipeline accurately. *(Completed)* |
| **Stage 6** | Initial Single-Page Frontend UI & Chart.js | Implemented initial 4-step single-page UI (`api.js`, `charts.js`, `main.js`, `index.html`, `styles.css`); browser audit identified layout/visibility issues leading to the Stage 7–8 workspace redesign. | Stage 5 | All backend/chart integrations verified; UX audit triggered workspace redesign. *(Completed)* |
| **Stage 7** | Root-Cause Audit, Design System & Persistent Shell (WS 1–2) | Audit 8 UI/data issues, add backwards-compatible `training_time_sec` in backend, build full-width light/dark shell (`tokens.css`, `styles.css`, `state.js`, `router.js`) and complete Workspaces 1 (Overview) & 2 (Dataset). | Stage 6 | 8-issue root-cause audit documented, full-width shell + theme toggle + WS 1 & 2 functional and verified. *(Completed)* |
| **Stage 8** | Training, Results, Comparison & Prediction Workspaces (WS 3–6) | Implement Workspaces 3 (`Configure & Train`), 4 (`Model Results`), 5 (`Model Comparison`), and 6 (`Predictions`) inside the new shell using real backend durations and theme-aware `ChartRegistry`. | Stage 7 | Complete end-to-end 6-workspace UI works without empty ghost cards, console errors, or chart leaks. *(Completed)* |
| **Stage 9** | End-to-End Testing & Edge-Case Hardening | Build comprehensive messy-dataset edge-case test suite (`pytest`) and full browser/API verification across all 6 workspaces. | Stage 8 | All tests pass; edge cases produce clean, informative responses and UI alerts. |
| **Stage 10** | Documentation Finalization & Production Polish | Create `README.md`, refine UX/error copy, run final full verification pass, and finalize `DEVELOPMENT_PROGRESS.md`. | Stage 9 | Clean repo, passing test suite, accurate `README.md` & `DEVELOPMENT_PROGRESS.md`, ready for release. |

---

## 9. Technical Risks, Edge Cases & Mitigations

| Area | Edge Case / Risk | Mitigation Strategy |
|---|---|---|
| **File Upload & Parsing** | Unsupported extensions, 0-byte files, corrupted CSVs, non-UTF-8 encodings, malformed/multi-sheet Excel files, fewer than minimum rows/columns (e.g., `< 10` rows or `< 2` columns). | Validate extension and size before reading; try UTF-8 then `latin-1` for CSV; read first sheet cleanly with `openpyxl` and catch parser exceptions (`EmptyDataError`, `ParserError`, `BadZipFile`) returning HTTP 400 with actionable messages. Enforce minimum row/column thresholds. |
| **Target Column Anomalies** | Missing values (`NaN`) in target; single-class target (only 1 unique value); high-cardinality/ID-like target (e.g., 100% unique strings/IDs); numeric column with few unique values (e.g., `0/1` or `1..5` ratings causing classification vs. regression ambiguity). | Drop rows where target is `NaN` and report dropped count; block training if `< 2` unique non-null target values; warn and block classification if target looks like a unique ID (`unique_ratio > 0.9` with many classes); classify integer columns with `<= 15` unique values (and `< 10%` unique ratio) as suggested `classification` with an explicit ambiguity note encouraging manual override if continuous regression is intended; validate manual overrides (e.g., block `regression` on non-numeric string targets). |
| **Data Leakage & High-Cardinality Features** | Fitting scalers/encoders on full dataset before split; ID/UUID columns inflating dimensionality in `OneHotEncoder`. | Always run `train_test_split` first; fit `ColumnTransformer` strictly on `X_train`; auto-detect and exclude ID-like feature columns (monotonic/all-unique strings or explicit ID heuristics) while surfacing excluded columns in metadata; cap `OneHotEncoder(max_categories=50, handle_unknown="infrequent_if_exist")` or `"ignore"` to prevent memory blowups. |
| **All Models Sequential Training** | An individual estimator fails (e.g., convergence failure, `LogisticRegression` or `SVC` on ill-conditioned data, `stratify` failure when a class has `< 2` samples). | Wrap each model fit/eval in `try/except` inside `train_all_models`, record `status: "failed"` + concise error message, and continue to remaining models. Fall back from stratified split to unstratified split (with warning) if minority class count `< 2`. Only fail the overall request if *zero* models succeed. |
| **Custom Single-Row Inference** | Missing fields, wrong data type (text in numeric input), extreme/out-of-range numbers, or unseen categorical values. | Validate payload types against `feature_schema` via Pydantic/custom validator; reject missing required inputs cleanly (or allow explicit null to be handled by the fitted `SimpleImputer` if configured, documenting behavior clearly); show range hints in UI without hard-blocking valid extrapolations; rely on `OneHotEncoder(handle_unknown="ignore")` so unseen categories never crash inference. |
| **Chart.js Lifecycle & Memory** | Switching between Single Model and All Models modes, or retraining on the same `<canvas>`, throws `"Canvas is already in use"` or leaks detached chart objects. | Centralize rendering in `charts.js` with a `chartInstances` map; always call `chart.destroy()` before creating a new `Chart` on any canvas and clear inactive mode containers on mode switches. |
