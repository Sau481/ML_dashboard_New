# Development Progress — ML Dashboard

## Completed Stages
- **Stage 0:** Repository Cleanup, State Initialization & Clean Push — Wiped legacy files preserving `.git/`, initialized `DEVELOPMENT_PROGRESS.md`.
- **Stage 1:** Requirement Analysis & System Architecture — Defined requirements, data flows, roadmap, and risk mitigations in `ARCHITECTURE.md`.
- **Stage 2:** Project Scaffolding & Environment Setup — Created `.gitignore`, `requirements.txt`, `.env.example`, `backend/core/`, `routes/health.py`, `main.py`, and baseline `frontend/`.
- **Stage 3:** Dataset Upload, Parsing & Target Profiling — Implemented CSV/Excel ingestion, profiling, last-column default target, task suggestion/override, and tests (`tests/test_upload_profiling.py`).
- **Stage 4:** Unified Preprocessing, Model Registry & Evaluation Core — Implemented split-first `ColumnTransformer`, 6+6 model registries, Single/All evaluation, Joblib artifacts, and tests (`tests/test_ml_core.py`).
- **Stage 5:** Training & Inference APIs — Implemented `/api/models`, `/api/models/{model_id}`, `/api/train/single`, `/api/train/all`, `/api/predict`, and tests (`tests/test_training_inference_api.py`).
- **Stage 6:** Initial Single-Page Frontend UI & Chart.js — Built initial 4-step single-page UI and `ChartRegistry` verified across backend/charts integration.
- **Stage 7:** Root-Cause Audit, Design System & Persistent Workspace Shell (Workspaces 1 & 2) — Completed 8-issue root-cause audit, added backwards-compatible `training_time_sec` / `total_training_time_sec` to `backend/schemas/training.py` and `backend/ml/trainer.py`, built the full-width light/dark LangSmith-inspired developer shell (`tokens.css`, `styles.css`, `state.js`, `router.js`), and implemented Workspaces 1 (`Overview`) and 2 (`Dataset`) with Stage 8 placeholders for Workspaces 3–6.

## Current Stage
Stage 7 completed; awaiting Stage 8.

## Pending Stages
- **Stage 8:** Training, Results, Comparison & Prediction Workspaces (Workspaces 3–6)
- **Stage 9:** End-to-End Testing & Edge-Case Hardening
- **Stage 10:** Documentation Finalization & Production Polish

## Implemented Features
- **Backend Core, ML Engine, APIs & Training Durations (Stages 2–5 & 7):** Full FastAPI + Scikit-learn + Joblib backend plus additive `training_time_sec` (`SingleModelEvaluation`, `LeaderboardEntry`) and `total_training_time_sec` (`AllModelsComparisonResult`).
- **Full-Width Developer Shell & Light/Dark Theme (Stage 7):** Sticky sidebar (6 workspaces with readiness pills and active dataset/model summary), topbar (title, API health pill, `localStorage`-persisted Light/Dark toggle), mobile drawer, and global `[hidden], .is-hidden { display: none !important; }` guard.
- **State & Hash Router (`state.js`, `router.js`):** Preserves dataset, target/task, activity log, and theme across workspace switches; unknown hashes fall back to `#overview`.
- **Workspace 1 — Overview:** Product guide, 4-step workflow cards, live Active Dataset & Active Model cards (with crisp empty states), real in-session Recent Activity feed, and quick workspace navigation.
- **Workspace 2 — Dataset:** Drag-and-drop/file-picker upload (`.csv`, `.xlsx`), 5-metric KPI strip, interactive Target Column & Task Type controls (default last column, auto-suggestion, manual override, warnings), and tabbed `Column Profiling` / `Sample Data Preview` inspector.
- **Workspaces 3–6 Shells:** Clean placeholder/readiness views wired to `WorkspaceRouter` for Stage 8 implementation.

## 8-Issue Root-Cause Audit Findings (Stage 7)
1. **Narrow centered layout:** Frontend CSS `.container { max-width: 1180px; margin: 0 auto; }` (`styles.css:35-38`). Fixed with full-width `.app-shell` grid.
2. **Empty regression cards visible during classification:** Frontend CSS `.chart-card { display: flex; }` (`styles.css:523`) overrode user-agent `[hidden] { display: none; }`. Fixed with `[hidden], .is-hidden { display: none !important; }` + workspace isolation.
3. **ROC curve not showing visible data:** Combination of CSS `[hidden]` override on `#roc-canvas-wrap` + dataset characteristic (`evaluator.py:129-143` intentionally returns `roc_curve: null` for multiclass targets; binary targets emit `{fpr, tpr, auc}`).
4. **Model comparison leaderboard appearing empty:** Frontend CSS `.results-panel { display: grid; }` (`styles.css:486`) overrode `#all-results-panel[hidden]`, exposing an empty table before All Models ran. Fixed via `[hidden] !important` + dedicated Workspace 5.
5. **Best-model selection showing a dash (`-`):** Same CSS `[hidden]` override exposed `<h3 id="best-model-title">—</h3>` (`index.html:299`) prior to All Models training. Fixed via `[hidden] !important` + dedicated Workspace 5.
6. **Custom inference age value outside displayed range:** `preprocessing.py:74-89` computes `min_value`, `max_value`, and `median_value` strictly from `X_train[col]` (`min <= median <= max` always holds); `main.js` did not hard-clamp inputs (allowing extrapolation) and `ColumnProfile` shows full-dataset range while `FeatureSpec` shows `X_train` range. No backend defect; Stage 8 UI will label `Training range` clearly.
7. **Lack of workflow separation:** Single long `<main>` page (`index.html`) stacked all 4 steps and both result modes. Fixed with 6-workspace router (`router.js`).
8. **Excessive vertical scrolling:** Caused by issues #1, #2, #4, and #7 combined. Fixed with full-width single-active-workspace layout.

## Architecture Decisions
- **Backwards-Compatible Duration Fields:** Added `training_time_sec` and `total_training_time_sec` (measured via `time.perf_counter()`) alongside existing `train_duration_ms` so existing contracts remain untouched.
- **CSS Specificity Guard:** Placed `[hidden], .is-hidden { display: none !important; }` at the top of `styles.css` so flex/grid utility classes never leak hidden panels.
- **Zero-Build Modular Vanilla JS:** Organized frontend into `state.js`, `api.js`, `charts.js`, `router.js`, and `main.js` (reconciled in `ARCHITECTURE.md`).

## Known Issues
- Live Chrome/Playwright interactive browser test was not executed (`playwright` is not installed in `.venv` and Chrome remote debugging was not active).
- Legacy binary `.xls` files require `xlrd` (returns HTTP 400 `unsupported_excel_engine`).
- Non-fatal warnings: `StarletteDeprecationWarning` on `TestClient` (`httpx 0.29.0`) and `FutureWarning` on `SVC(probability=True)` (`scikit-learn 1.9.1`).

## Test Results
- **JavaScript Syntax Checks (`node --check` on `state.js`, `api.js`, `charts.js`, `router.js`, `main.js`):** **Passed** (exit code `0`).
- **DOM ID & XSS Audit (`frontend/index.html` vs. `state.js`, `router.js`, `main.js`):** **Passed** (`54` referenced DOM IDs verified; `.innerHTML` used only to clear containers `= ""`).
- **Full `pytest` Run (`.\.venv\Scripts\python.exe -m pytest -v`):** **18 passed, 0 failed** in `5.52s` (including new `training_time_sec` and `total_training_time_sec` assertions).
- **Live `uvicorn` Static Assets + WS 1–2 APIs + Node VM `StateStore`/`WorkspaceRouter` Verification (port `8021`):** **Passed** (`STAGE7_SHELL_OK { staticCount: 8, fallbackWorkspace: 'overview', theme: 'dark', activities: 2 }`) — verified HTTP 200 on all 8 HTML/CSS/JS files, CSV upload, target analysis + manual override, `#unknown_route` fallback to `overview`, dark theme `localStorage` persistence, and `activityLog` updates. Temporary files cleaned up afterwards.
- **Live Browser Render Check:** Not executed (no headless browser runner in `.venv` / Chrome remote debugging inactive).

## Important Files and Modules
- `backend/schemas/training.py` & `backend/ml/trainer.py` — Additive `training_time_sec` & `total_training_time_sec`.
- `frontend/css/tokens.css` & `frontend/css/styles.css` — Light/dark design system and full-width 6-workspace shell.
- `frontend/index.html` — Persistent sidebar, topbar, Overview (WS 1), Dataset (WS 2), and Stage 8 shells (WS 3–6).
- `frontend/js/state.js` & `frontend/js/router.js` — Centralized `StateStore` and hash `WorkspaceRouter`.
- `frontend/js/main.js` — Overview & Dataset controllers.

## Next Recommended Action
User commits and pushes Stage 7 changes, then proceed to **Stage 8: Training, Results, Comparison & Prediction Workspaces (Workspaces 3–6)**.
