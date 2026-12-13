# Development Progress — ML Dashboard

## Completed Stages
- **Stage 0:** Repository Cleanup, State Initialization & Clean Push — Wiped legacy files preserving `.git/`, initialized `DEVELOPMENT_PROGRESS.md`.
- **Stage 1:** Requirement Analysis & System Architecture — Defined requirements, data flows, roadmap, and risk mitigations in `ARCHITECTURE.md`.
- **Stage 2:** Project Scaffolding & Environment Setup — Created `.gitignore`, `requirements.txt`, `.env.example`, `backend/core/`, `routes/health.py`, `main.py`, and baseline `frontend/`.
- **Stage 3:** Dataset Upload, Parsing & Target Profiling — Implemented CSV/Excel ingestion, profiling, last-column default target, task suggestion/override, and tests (`tests/test_upload_profiling.py`).
- **Stage 4:** Unified Preprocessing, Model Registry & Evaluation Core — Implemented split-first `ColumnTransformer`, 6+6 model registries, Single/All evaluation, Joblib artifacts, and tests (`tests/test_ml_core.py`).
- **Stage 5:** Training & Inference APIs — Implemented `/api/models`, `/api/models/{model_id}`, `/api/train/single`, `/api/train/all`, `/api/predict`, and tests (`tests/test_training_inference_api.py`).
- **Stage 6:** Initial Single-Page Frontend UI & Chart.js — Built initial 4-step single-page UI and `ChartRegistry` verified across backend/charts integration.
- **Stage 7:** Root-Cause Audit, Design System & Persistent Workspace Shell (Workspaces 1 & 2) — Completed 8-issue root-cause audit, added backwards-compatible `training_time_sec` / `total_training_time_sec` to `backend/schemas/training.py` and `backend/ml/trainer.py`, built the full-width light/dark developer shell (`tokens.css`, `styles.css`, `state.js`, `router.js`), and implemented Workspaces 1 (`Overview`) and 2 (`Dataset`).
- **Stage 8:** Training, Model Results, Model Comparison & Predictions Workspaces (Workspaces 3–6) — Implemented Workspaces 3 (`Configure & Train`), 4 (`Model Results` — Single Model only), 5 (`Model Comparison` — All Models only), and 6 (`Predictions` — dynamic `feature_schema` form with model source switching and probability chart) inside `frontend/index.html`, `frontend/css/styles.css`, `frontend/js/state.js`, `frontend/js/workspaces.js`, `frontend/js/main.js`, and theme-aware `frontend/js/charts.js`.

## Current Stage
Stage 8 completed; awaiting Stage 9.

## Pending Stages
- **Stage 9:** End-to-End Testing & Edge-Case Hardening
- **Stage 10:** Documentation Finalization & Production Polish

## Implemented Features
- **Full 6-Workspace Developer Studio (`frontend/`):**
  - **Workspace 1 (`Overview`):** Product guide, live Active Dataset & Active Model cards, real in-session `Recent Session Activity` log (recording uploads, target updates, training runs, and predictions), and quick workspace actions.
  - **Workspace 2 (`Dataset`):** Drag-and-drop/file upload (`.csv`, `.xlsx`), 5-metric KPI strip, Target selector defaulting to last column, auto-suggested task + manual override, warnings, and tabbed `Column Profiling` / `Sample Data Preview`.
  - **Workspace 3 (`Configure & Train`):** Dataset/target/task summary strip, `Single Model` vs. `All Models Comparison` mode cards, dynamic `GET /api/models?task_type=...` selector (hidden in All Models mode), `0.10–0.50` Train/Test split slider, spinner/disable guard, and automatic navigation to `#results` or `#comparison`.
  - **Workspace 4 (`Model Results` — Single Model):** Header strip with real `training_time_sec`, KPI metrics, task-isolated diagnostic cards (2D theme-safe Confusion Matrix heatmap, Per-Class Metrics, Binary ROC Curve with `y = x` & compact multiclass note; Actual vs. Predicted with `y = x`, Residuals with `y = 0`, Residual Histogram; Top Feature Importances with compact note when unsupported).
  - **Workspace 5 (`Model Comparison` — All Models):** Best Model banner with `total_training_time_sec` and succeeded/failed counts, ranked leaderboard table with individual `training_time_sec` and isolated failed-model badges, Primary Metric Comparison bar chart, and Training Duration Comparison bar chart.
  - **Workspace 6 (`Predictions`):** Active model banner with optional switcher between latest Single Model & All Models Best Model when both exist in session, dynamic `feature_schema` inputs explicitly labeled `Training range: min to max (median: X)`, custom/unseen categorical input, `"Fill Training Defaults"`, `"Clear Form"`, finite-number validation, and classification probability bar chart (`0%–100%`).
  - **Theme-Aware `ChartRegistry` (`frontend/js/charts.js`):** Reads Light/Dark CSS custom properties via `getComputedStyle` and re-renders active charts cleanly when toggling theme.

## Architecture Decisions
- **Modular Workspace View Layer:** Separated Workspaces 3–6 view rendering and event handlers into `frontend/js/workspaces.js` (`WorkspaceViews`), keeping `main.js` focused on bootstrap, theme wiring, and Workspaces 1–2 (reconciled in `ARCHITECTURE.md`).
- **Dual-Model Prediction Source Switcher:** `StateStore` retains both `singleModelChoice` and `allBestModelChoice` in the current session so users can test either pipeline in Workspace 6 without re-training, clearing both cleanly on dataset/target changes.
- **Theme-Safe Confusion Matrix & Charts:** Confusion matrix text color uses `var(--text-primary)` for low-intensity cells and `#ffffff` for high-intensity cells; Chart.js axis/legend/tooltip colors adapt dynamically to `[data-theme="light"|"dark"]`.

## Known Issues
- Live Chrome/Playwright interactive browser test was not executed (`playwright` is not installed in `.venv` and Chrome remote debugging was not active).
- Legacy binary `.xls` files require `xlrd` (returns HTTP 400 `unsupported_excel_engine`).
- Non-fatal warnings: `StarletteDeprecationWarning` on `TestClient` (`httpx 0.29.0`) and `FutureWarning` on `SVC(probability=True)` (`scikit-learn 1.9.1`).

## Test Results
- **JavaScript Syntax Checks (`node --check` on `state.js`, `api.js`, `charts.js`, `router.js`, `workspaces.js`, `main.js`):** **Passed** (exit code `0`).
- **DOM ID & XSS Audit (`frontend/index.html` vs. `state.js`, `router.js`, `workspaces.js`, `main.js`):** **Passed** (`110` referenced DOM IDs verified; `.innerHTML` used strictly to clear containers `= ""` while rendering data via `textContent`).
- **Full `pytest` Run (`.\.venv\Scripts\python.exe -m pytest -v`):** **18 passed, 0 failed** in `7.75s` (`tests/test_ml_core.py`, `tests/test_training_inference_api.py`, `tests/test_upload_profiling.py`).
- **Live `uvicorn` + Node VM Stages 0–8 Pre-Push Audit (port `8023`):** **Passed** (`FULL_STAGES_0_8_AUDIT_OK { staticFilesVerified: 9, renderedCount: 14, destroyedCount: 8, themeTested: 'dark' }`) — verified HTTP 200 on all 9 HTML/CSS/JS assets, `/health`, JSON `404`/`400`/`422` errors, binary & multiclass `.csv` classification (`roc_curve: null`, KNN `feature_importance: null`), `.xlsx` regression (`ridge` + SVR `feature_importance: null`), failed-model exclusion from `renderAllModelsDuration`, dual `single` <-> `all_best` switching, Light->Dark theme chart re-rendering (`#ffffff` -> `#111827`), degenerate `minX === maxX` residual padding, and `singleModelChoice`/`allBestModelChoice` reset on target change. Temporary files removed afterwards.
- **Live Browser Render Check:** Not executed (`playwright` is not installed in `.venv` and Chrome remote debugging was not active).

## Important Files and Modules
- `frontend/index.html` & `frontend/css/styles.css` — Full 6-workspace layout, modes, diagnostic grids, leaderboard, and inference form.
- `frontend/js/state.js` — `StateStore` managing dataset, target, Single/All results, dual prediction model choices, activity log, and theme.
- `frontend/js/charts.js` — Theme-aware `ChartRegistry` including `renderAllModelsDuration`.
- `frontend/js/workspaces.js` — `WorkspaceViews` controllers for Workspaces 3–6.
- `frontend/js/main.js` — Bootstrap, theme re-render wiring, and Workspaces 1–2 controllers.

## Next Recommended Action
User commits and pushes Stage 8 changes, then proceed to **Stage 9: End-to-End Testing & Edge-Case Hardening**.
