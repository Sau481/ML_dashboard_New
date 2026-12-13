/**
 * View controllers for Workspaces 3 (Configure & Train), 4 (Model Results),
 * 5 (Model Comparison), and 6 (Predictions).
 */
const WorkspaceViews = (() => {
  let renderedPredictionModelId = null;

  function formatMetricValue(name, value) {
    if (value === null || value === undefined || typeof value !== "number" || !Number.isFinite(value)) {
      return "N/A";
    }
    if (name === "mape") return `${value.toFixed(2)}%`;
    if (
      name === "accuracy" ||
      name === "precision_weighted" ||
      name === "recall_weighted" ||
      name === "f1_weighted" ||
      name === "precision_macro" ||
      name === "recall_macro" ||
      name === "f1_macro" ||
      name === "roc_auc"
    ) {
      return `${(value * 100).toFixed(2)}%`;
    }
    return value.toFixed(4);
  }

  function formatMetricLabel(key) {
    const labels = {
      accuracy: "Accuracy",
      f1_weighted: "Weighted F1",
      precision_weighted: "Weighted Precision",
      recall_weighted: "Weighted Recall",
      f1_macro: "Macro F1",
      precision_macro: "Macro Precision",
      recall_macro: "Macro Recall",
      roc_auc: "ROC-AUC",
      r2: "R² Score",
      rmse: "RMSE",
      mae: "MAE",
      mse: "MSE",
      mape: "MAPE",
    };
    return labels[key] || key;
  }

  function formatDurationSec(sec, ms) {
    if (typeof sec === "number" && Number.isFinite(sec)) {
      return `${sec.toFixed(3)}s`;
    }
    if (typeof ms === "number" && Number.isFinite(ms)) {
      return `${(ms / 1000).toFixed(3)}s`;
    }
    return "—";
  }

  function createChip(text) {
    const span = document.createElement("span");
    span.className = "diag-chip mono";
    span.textContent = text;
    return span;
  }

  function renderWarnings(elementId, titleText, warnings) {
    const container = document.getElementById(elementId);
    if (!container) return;
    container.innerHTML = "";
    if (!warnings || warnings.length === 0) {
      container.hidden = true;
      return;
    }
    const title = document.createElement("strong");
    title.textContent = titleText;
    const ul = document.createElement("ul");
    for (const w of warnings) {
      const li = document.createElement("li");
      li.textContent = w;
      ul.appendChild(li);
    }
    container.appendChild(title);
    container.appendChild(ul);
    container.hidden = false;
  }

  /* ---------- Workspace 3: Configure & Train ---------- */

  async function ensureModelsLoaded(taskType) {
    if (!taskType) return;
    const state = window.StateStore.getState();
    let models = state.modelsByTask[taskType];
    if (!models || models.length === 0) {
      try {
        const res = await window.ApiClient.fetchModels(taskType);
        models = res.models || [];
        window.StateStore.setModelsForTask(taskType, models);
      } catch (err) {
        const errEl = document.getElementById("training-error");
        if (errEl) {
          errEl.textContent = `Failed to load models: ${err.message}`;
          errEl.hidden = false;
        }
      }
    }
  }

  function syncTrainWorkspace(state) {
    const emptyEl = document.getElementById("train-empty-state");
    const readyEl = document.getElementById("train-ready-panel");
    if (!emptyEl || !readyEl) return;

    const ds = state.dataset;
    const ta = state.targetAnalysis;
    if (!ds || !ta) {
      emptyEl.hidden = false;
      readyEl.hidden = true;
      return;
    }

    emptyEl.hidden = true;
    readyEl.hidden = false;

    document.getElementById("train-ds-chip").textContent = `Dataset: ${ds.filename} (${ds.rowCount}×${ds.columnCount})`;
    document.getElementById("train-target-chip").textContent = `Target: ${ta.target_column}`;
    const taskBadge = document.getElementById("train-task-badge");
    taskBadge.textContent = ta.selected_task === "classification" ? "Classification" : "Regression";

    const modeSingleBtn = document.getElementById("mode-btn-single");
    const modeAllBtn = document.getElementById("mode-btn-all");
    const modelGroup = document.getElementById("single-model-select-group");
    const trainBtn = document.getElementById("train-submit-btn");
    const trainSpinner = document.getElementById("train-spinner");
    const trainLabel = document.getElementById("train-btn-label");

    modeSingleBtn?.classList.toggle("is-active", state.trainingMode === "single");
    modeAllBtn?.classList.toggle("is-active", state.trainingMode === "all");
    if (modelGroup) {
      modelGroup.hidden = state.trainingMode !== "single";
    }

    const select = document.getElementById("model-select");
    const hint = document.getElementById("model-description-hint");
    const models = state.modelsByTask[ta.selected_task] || [];
    if (select) {
      const currentVal = select.value;
      const existingKeys = Array.from(select.options).map((o) => o.value).join(",");
      const nextKeys = models.map((m) => m.key).join(",");
      if (existingKeys !== nextKeys) {
        select.innerHTML = "";
        for (const m of models) {
          const opt = document.createElement("option");
          opt.value = m.key;
          opt.textContent = m.name;
          opt.dataset.description = m.description || "";
          select.appendChild(opt);
        }
        if (currentVal && models.some((m) => m.key === currentVal)) {
          select.value = currentVal;
        }
      }
      const activeOpt = select.options[select.selectedIndex];
      if (hint) hint.textContent = activeOpt?.dataset?.description || "";
    }

    const testPct = Math.round(state.testSize * 100);
    const trainPct = 100 - testPct;
    const testInput = document.getElementById("test-size-input");
    if (testInput && Number(testInput.value) !== state.testSize) {
      testInput.value = String(state.testSize);
    }
    const readout = document.getElementById("test-size-readout");
    if (readout) readout.textContent = `${trainPct}% Train / ${testPct}% Test`;

    if (trainBtn) trainBtn.disabled = state.isTraining;
    if (trainSpinner) trainSpinner.hidden = !state.isTraining;
    if (trainLabel) {
      if (state.isTraining) {
        trainLabel.textContent =
          state.trainingMode === "single" ? "Training Model..." : "Training All Models...";
      } else {
        trainLabel.textContent =
          state.trainingMode === "single"
            ? "Train Selected Model"
            : "Train & Compare All Models";
      }
    }
  }

  /* ---------- Workspace 4: Model Results (Single Model) ---------- */

  function renderConfusionMatrixHeatmap(containerId, cmPayload) {
    const container = document.getElementById(containerId);
    if (!container) return;
    container.innerHTML = "";

    const labels = cmPayload?.labels || [];
    const matrix = cmPayload?.matrix || [];
    if (labels.length === 0 || matrix.length === 0) return;

    const maxCount = Math.max(1, ...matrix.flat());
    const table = document.createElement("table");
    table.className = "cm-table";

    const thead = document.createElement("thead");
    const headRow = document.createElement("tr");
    const corner = document.createElement("th");
    corner.textContent = "Actual \\ Predicted";
    headRow.appendChild(corner);
    for (const predLabel of labels) {
      const th = document.createElement("th");
      th.textContent = predLabel;
      headRow.appendChild(th);
    }
    thead.appendChild(headRow);
    table.appendChild(thead);

    const tbody = document.createElement("tbody");
    matrix.forEach((rowCounts, rowIdx) => {
      const tr = document.createElement("tr");
      const rowHead = document.createElement("th");
      rowHead.textContent = labels[rowIdx] ?? String(rowIdx);
      tr.appendChild(rowHead);

      const rowTotal = rowCounts.reduce((acc, v) => acc + v, 0);
      rowCounts.forEach((count) => {
        const td = document.createElement("td");
        td.className = "cm-cell mono";

        const intensity = count / maxCount;
        const alpha = (0.10 + intensity * 0.72).toFixed(2);
        td.style.backgroundColor = `rgba(13, 148, 136, ${alpha})`;
        td.style.color = intensity > 0.52 ? "#ffffff" : "var(--text-primary)";

        const countSpan = document.createElement("span");
        countSpan.textContent = String(count);
        const pctSpan = document.createElement("span");
        pctSpan.className = "cm-sub";
        const pct = rowTotal > 0 ? ((count / rowTotal) * 100).toFixed(1) : "0.0";
        pctSpan.textContent = `${pct}%`;

        td.appendChild(countSpan);
        td.appendChild(pctSpan);
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });

    table.appendChild(tbody);
    container.appendChild(table);
  }

  function renderSingleResultsCharts(response) {
    const evalData = response.evaluation;
    const charts = evalData.charts || {};
    const isCls = evalData.task_type === "classification";

    if (isCls) {
      window.ChartRegistry.destroyChart("chart-actual-vs-pred");
      window.ChartRegistry.destroyChart("chart-residuals");
      window.ChartRegistry.destroyChart("chart-residual-hist");

      window.ChartRegistry.renderPerClassMetrics("chart-class-metrics", charts.class_metrics);
      if (charts.roc_curve) {
        window.ChartRegistry.renderRocCurve("chart-roc-curve", charts.roc_curve);
      } else {
        window.ChartRegistry.destroyChart("chart-roc-curve");
      }
    } else {
      window.ChartRegistry.destroyChart("chart-class-metrics");
      window.ChartRegistry.destroyChart("chart-roc-curve");

      window.ChartRegistry.renderActualVsPredicted(
        "chart-actual-vs-pred",
        charts.actual_vs_predicted
      );
      window.ChartRegistry.renderResiduals("chart-residuals", charts.residuals);
      window.ChartRegistry.renderResidualHistogram(
        "chart-residual-hist",
        charts.residual_histogram
      );
    }

    if (charts.feature_importance) {
      window.ChartRegistry.renderFeatureImportance(
        "chart-feature-importance",
        charts.feature_importance
      );
    } else {
      window.ChartRegistry.destroyChart("chart-feature-importance");
    }
  }

  function syncResultsWorkspace(state) {
    const emptyEl = document.getElementById("results-empty-state");
    const contentEl = document.getElementById("results-content");
    if (!emptyEl || !contentEl) return;

    const response = state.singleResult;
    if (!response) {
      emptyEl.hidden = false;
      contentEl.hidden = true;
      return;
    }

    emptyEl.hidden = true;
    contentEl.hidden = false;

    const evalData = response.evaluation;
    const isCls = evalData.task_type === "classification";

    document.getElementById("results-task-badge").textContent = isCls
      ? "Single Classification"
      : "Single Regression";
    document.getElementById("results-model-title").textContent = evalData.model_name;

    const metaRow = document.getElementById("results-meta-row");
    metaRow.innerHTML = "";
    metaRow.appendChild(createChip(`Target: ${response.target_column}`));
    metaRow.appendChild(
      createChip(`Duration: ${formatDurationSec(evalData.training_time_sec, evalData.train_duration_ms)}`)
    );
    metaRow.appendChild(createChip(`Train: ${evalData.train_rows} · Test: ${evalData.test_rows}`));
    metaRow.appendChild(createChip(`Split: ${evalData.split_strategy}`));
    if (evalData.dropped_target_rows > 0) {
      metaRow.appendChild(createChip(`Dropped target NaNs: ${evalData.dropped_target_rows}`));
    }
    if (evalData.dropped_feature_columns?.length > 0) {
      metaRow.appendChild(
        createChip(`Excluded: ${evalData.dropped_feature_columns.join(", ")}`)
      );
    }

    renderWarnings("results-warnings", "Training Notes:", evalData.warnings);

    const metricsGrid = document.getElementById("results-metrics-grid");
    metricsGrid.innerHTML = "";
    const metricOrder = isCls
      ? ["accuracy", "f1_weighted", "precision_weighted", "recall_weighted", "roc_auc", "f1_macro"]
      : ["r2", "rmse", "mae", "mse", "mape"];

    for (const key of metricOrder) {
      const val = evalData.metrics?.[key];
      const box = document.createElement("div");
      box.className = `kpi-box${key === evalData.primary_metric_name ? " is-primary" : ""}`;
      const labelEl = document.createElement("span");
      labelEl.className = "kv-label";
      labelEl.textContent = formatMetricLabel(key);
      const valEl = document.createElement("span");
      valEl.className = "kv-value mono";
      valEl.textContent = formatMetricValue(key, val);
      box.appendChild(labelEl);
      box.appendChild(valEl);
      metricsGrid.appendChild(box);
    }

    // Strictly hide opposite-task cards
    document.getElementById("card-confusion-matrix").hidden = !isCls;
    document.getElementById("card-class-metrics").hidden = !isCls;
    document.getElementById("card-roc-curve").hidden = !isCls;
    document.getElementById("card-actual-vs-pred").hidden = isCls;
    document.getElementById("card-residuals").hidden = isCls;
    document.getElementById("card-residual-hist").hidden = isCls;

    const charts = evalData.charts || {};
    if (isCls) {
      renderConfusionMatrixHeatmap("confusion-matrix-container", charts.confusion_matrix);

      const rocWrap = document.getElementById("roc-canvas-wrap");
      const rocEmpty = document.getElementById("roc-empty-note");
      const aucChip = document.getElementById("roc-auc-chip");
      if (charts.roc_curve) {
        rocWrap.hidden = false;
        rocEmpty.hidden = true;
        if (typeof charts.roc_curve.auc === "number") {
          aucChip.textContent = `AUC: ${charts.roc_curve.auc.toFixed(4)}`;
          aucChip.hidden = false;
        } else {
          aucChip.hidden = true;
        }
      } else {
        rocWrap.hidden = true;
        aucChip.hidden = true;
        rocEmpty.textContent =
          "ROC curve is generated for binary classification when probability or decision scores are available (not applicable to multiclass targets).";
        rocEmpty.hidden = false;
      }
    }

    const fiCard = document.getElementById("card-feature-importance");
    const fiWrap = document.getElementById("fi-canvas-wrap");
    const fiEmpty = document.getElementById("fi-empty-note");
    fiCard.hidden = false;
    if (charts.feature_importance) {
      fiWrap.hidden = false;
      fiEmpty.hidden = true;
    } else {
      fiWrap.hidden = true;
      fiEmpty.textContent = `${evalData.model_name} does not expose feature importances or linear coefficients.`;
      fiEmpty.hidden = false;
    }

    renderSingleResultsCharts(response);
  }

  /* ---------- Workspace 5: Model Comparison (All Models) ---------- */

  function renderComparisonCharts(response) {
    const comp = response.comparison;
    window.ChartRegistry.renderAllModelsPrimary(
      "chart-comparison-primary",
      comp.comparison_chart,
      comp.task_type
    );
    window.ChartRegistry.renderAllModelsDuration(
      "chart-comparison-duration",
      comp.leaderboard
    );
  }

  function syncComparisonWorkspace(state) {
    const emptyEl = document.getElementById("comparison-empty-state");
    const contentEl = document.getElementById("comparison-content");
    if (!emptyEl || !contentEl) return;

    const response = state.allResult;
    if (!response) {
      emptyEl.hidden = false;
      contentEl.hidden = true;
      return;
    }

    emptyEl.hidden = true;
    contentEl.hidden = false;

    const comp = response.comparison;
    const isCls = comp.task_type === "classification";
    const bestScoreStr = formatMetricValue(comp.primary_metric_name, comp.best_model_score);

    document.getElementById("comparison-best-title").textContent =
      `${comp.best_model_name} — ${formatMetricLabel(comp.primary_metric_name)}: ${bestScoreStr}`;

    const succeededCount = comp.leaderboard.filter((e) => e.status === "success").length;
    const failedCount = comp.leaderboard.length - succeededCount;

    const metaRow = document.getElementById("comparison-meta-row");
    metaRow.innerHTML = "";
    metaRow.appendChild(createChip(`Target: ${response.target_column} (${comp.task_type})`));
    metaRow.appendChild(
      createChip(`Total Duration: ${formatDurationSec(comp.total_training_time_sec, null)}`)
    );
    metaRow.appendChild(createChip(`Models: ${succeededCount} succeeded / ${failedCount} failed`));
    metaRow.appendChild(createChip(`Train: ${comp.train_rows} · Test: ${comp.test_rows}`));

    renderWarnings("comparison-warnings", "Comparison Notes:", comp.warnings);

    const thead = document.querySelector("#leaderboard-table thead");
    const tbody = document.querySelector("#leaderboard-table tbody");
    thead.innerHTML = "";
    tbody.innerHTML = "";

    const headers = isCls
      ? ["Rank", "Model", "Status", "Weighted F1", "Accuracy", "Precision", "Recall", "Duration"]
      : ["Rank", "Model", "Status", "R² Score", "RMSE", "MAE", "Duration"];

    const headerRow = document.createElement("tr");
    for (const h of headers) {
      const th = document.createElement("th");
      th.textContent = h;
      headerRow.appendChild(th);
    }
    thead.appendChild(headerRow);

    for (const entry of comp.leaderboard) {
      const tr = document.createElement("tr");
      if (entry.rank === 1) tr.classList.add("is-best-row");
      if (entry.status === "failed") tr.classList.add("is-failed-row");

      const sm = entry.summary_metrics || {};
      const durText = formatDurationSec(entry.training_time_sec, entry.train_duration_ms);
      const statusText =
        entry.status === "success" ? "Succeeded" : `Failed: ${entry.error || "error"}`;

      const rowCells = isCls
        ? [
            entry.rank !== null ? `#${entry.rank}` : "—",
            entry.model_name,
            statusText,
            formatMetricValue("f1_weighted", sm.f1_weighted),
            formatMetricValue("accuracy", sm.accuracy),
            formatMetricValue("precision_weighted", sm.precision_weighted),
            formatMetricValue("recall_weighted", sm.recall_weighted),
            durText,
          ]
        : [
            entry.rank !== null ? `#${entry.rank}` : "—",
            entry.model_name,
            statusText,
            formatMetricValue("r2", sm.r2),
            formatMetricValue("rmse", sm.rmse),
            formatMetricValue("mae", sm.mae),
            durText,
          ];

      rowCells.forEach((text, idx) => {
        const td = document.createElement("td");
        if (idx === 0 || idx >= 3) td.className = "mono";
        if (idx === 2) {
          const badge = document.createElement("span");
          badge.className = `badge ${entry.status === "success" ? "badge-success" : "badge-danger"}`;
          badge.textContent = text;
          badge.title = text;
          td.appendChild(badge);
        } else {
          td.textContent = text;
        }
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    }

    document.getElementById("comparison-primary-title").textContent =
      `${formatMetricLabel(comp.primary_metric_name)} Comparison (Ranked)`;

    renderComparisonCharts(response);
  }

  /* ---------- Workspace 6: Predictions ---------- */

  function buildInferenceFields(featureSchema) {
    const grid = document.getElementById("inference-fields-grid");
    if (!grid) return;
    grid.innerHTML = "";

    for (const spec of featureSchema || []) {
      const field = document.createElement("div");
      field.className = "form-field";

      const label = document.createElement("label");
      const inputId = `infer-field-${spec.name}`;
      label.setAttribute("for", inputId);
      label.textContent = `${spec.name} (${spec.kind})`;
      field.appendChild(label);

      if (spec.kind === "numeric") {
        const input = document.createElement("input");
        input.type = "number";
        input.step = "any";
        input.id = inputId;
        input.className = "text-input mono";
        input.dataset.featureName = spec.name;
        input.dataset.featureKind = "numeric";
        input.placeholder =
          spec.median_value !== null && spec.median_value !== undefined
            ? `Median: ${spec.median_value} (blank = impute)`
            : "Leave blank to impute";

        const hint = document.createElement("span");
        hint.className = "field-hint mono";
        const medStr =
          spec.median_value !== null && spec.median_value !== undefined
            ? ` · median: ${spec.median_value}`
            : "";
        hint.textContent = `Training range: ${spec.min_value ?? "—"} to ${spec.max_value ?? "—"}${medStr}`;
        field.appendChild(input);
        field.appendChild(hint);
      } else {
        const select = document.createElement("select");
        select.id = inputId;
        select.className = "select-input";
        select.dataset.featureName = spec.name;
        select.dataset.featureKind = "categorical";

        const blankOpt = document.createElement("option");
        blankOpt.value = "";
        blankOpt.textContent = spec.default_value
          ? `(Auto-impute — default: ${spec.default_value})`
          : "(Auto-impute)";
        select.appendChild(blankOpt);

        for (const cat of spec.categories || []) {
          const opt = document.createElement("option");
          opt.value = cat;
          opt.textContent = cat;
          select.appendChild(opt);
        }

        const customOpt = document.createElement("option");
        customOpt.value = "__custom__";
        customOpt.textContent = "Custom / unseen value...";
        select.appendChild(customOpt);

        const customInput = document.createElement("input");
        customInput.type = "text";
        customInput.className = "text-input custom-cat-input";
        customInput.placeholder = `Enter custom ${spec.name}`;
        customInput.hidden = true;
        customInput.dataset.customFor = spec.name;

        select.addEventListener("change", () => {
          customInput.hidden = select.value !== "__custom__";
          if (!customInput.hidden) customInput.focus();
        });

        field.appendChild(select);
        field.appendChild(customInput);
      }

      grid.appendChild(field);
    }
  }

  function _findFeatureElement(grid, featureName) {
    const candidates = grid.querySelectorAll("[data-feature-name]");
    for (const el of candidates) {
      if (el.dataset.featureName === featureName) return el;
    }
    return null;
  }

  function _findCustomInput(grid, featureName) {
    const candidates = grid.querySelectorAll("[data-custom-for]");
    for (const el of candidates) {
      if (el.dataset.customFor === featureName) return el;
    }
    return null;
  }

  function fillInferenceDefaults() {
    const { activeModel } = window.StateStore.getState();
    const grid = document.getElementById("inference-fields-grid");
    if (!grid || !activeModel) return;

    for (const spec of activeModel.featureSchema || []) {
      const el = _findFeatureElement(grid, spec.name);
      if (!el) continue;

      if (spec.kind === "numeric") {
        el.value =
          spec.default_value !== null && spec.default_value !== undefined
            ? String(spec.default_value)
            : "";
      } else if (el instanceof HTMLSelectElement) {
        el.value = spec.default_value ? String(spec.default_value) : "";
        const customInput = _findCustomInput(grid, spec.name);
        if (customInput) {
          customInput.hidden = true;
          customInput.value = "";
        }
      }
    }
  }

  function clearInferenceForm() {
    const { activeModel } = window.StateStore.getState();
    const grid = document.getElementById("inference-fields-grid");
    if (!grid || !activeModel) return;

    for (const spec of activeModel.featureSchema || []) {
      const el = _findFeatureElement(grid, spec.name);
      if (!el) continue;
      el.value = "";
      const customInput = _findCustomInput(grid, spec.name);
      if (customInput) {
        customInput.hidden = true;
        customInput.value = "";
      }
    }
  }

  function collectInferenceFeatures() {
    const { activeModel } = window.StateStore.getState();
    const grid = document.getElementById("inference-fields-grid");
    const features = {};
    if (!grid || !activeModel) return features;

    for (const spec of activeModel.featureSchema || []) {
      const el = _findFeatureElement(grid, spec.name);
      if (!el) continue;

      if (spec.kind === "numeric") {
        const raw = el.value.trim();
        if (raw === "") {
          features[spec.name] = null;
        } else {
          const parsed = Number(raw);
          if (!Number.isFinite(parsed)) {
            throw new Error(`Feature '${spec.name}' must be a finite number.`);
          }
          features[spec.name] = parsed;
        }
      } else if (el instanceof HTMLSelectElement) {
        if (el.value === "__custom__") {
          const customInput = _findCustomInput(grid, spec.name);
          const customVal = customInput ? customInput.value.trim() : "";
          features[spec.name] = customVal === "" ? null : customVal;
        } else {
          features[spec.name] = el.value === "" ? null : el.value;
        }
      }
    }
    return features;
  }

  function renderPredictionCard(predictionData) {
    const card = document.getElementById("prediction-result-card");
    if (!card) return;
    if (!predictionData) {
      card.hidden = true;
      window.ChartRegistry.destroyChart("chart-prediction-probs");
      return;
    }

    card.hidden = false;
    document.getElementById("prediction-target-label").textContent =
      `Predicted ${predictionData.target_column}`;
    document.getElementById("prediction-value").textContent = String(predictionData.prediction);
    document.getElementById("prediction-model-note").textContent =
      `Model: ${predictionData.model_name} (${predictionData.task_type})`;

    const probWrap = document.getElementById("prediction-prob-wrap");
    if (predictionData.probabilities && Object.keys(predictionData.probabilities).length > 0) {
      probWrap.hidden = false;
      window.ChartRegistry.renderPredictionProbabilities(
        "chart-prediction-probs",
        predictionData.probabilities
      );
    } else {
      window.ChartRegistry.destroyChart("chart-prediction-probs");
      probWrap.hidden = true;
    }
  }

  function syncPredictionsWorkspace(state) {
    const emptyEl = document.getElementById("predictions-empty-state");
    const contentEl = document.getElementById("predictions-content");
    if (!emptyEl || !contentEl) return;

    const active = state.activeModel;
    if (!active) {
      emptyEl.hidden = false;
      contentEl.hidden = true;
      renderedPredictionModelId = null;
      window.ChartRegistry.destroyChart("chart-prediction-probs");
      return;
    }

    emptyEl.hidden = true;
    contentEl.hidden = false;

    document.getElementById("predict-mode-badge").textContent = active.mode;
    document.getElementById("predict-model-title").textContent = active.modelName;

    const metaRow = document.getElementById("predict-meta-row");
    metaRow.innerHTML = "";
    metaRow.appendChild(createChip(`Target: ${active.targetColumn} (${active.taskType})`));
    metaRow.appendChild(createChip(active.primaryMetricLabel));
    metaRow.appendChild(createChip(`ID: ${active.modelId}`));

    const switchWrap = document.getElementById("predict-source-switch-wrap");
    const switchSelect = document.getElementById("predict-source-select");
    const bothExist = Boolean(state.singleModelChoice && state.allBestModelChoice);
    if (switchWrap && switchSelect) {
      switchWrap.hidden = !bothExist;
      if (bothExist) {
        switchSelect.value = active.sourceKey;
      }
    }

    if (renderedPredictionModelId !== active.modelId) {
      renderedPredictionModelId = active.modelId;
      buildInferenceFields(active.featureSchema);
      const errEl = document.getElementById("inference-error");
      if (errEl) {
        errEl.textContent = "";
        errEl.hidden = true;
      }
    }

    renderPredictionCard(state.lastPrediction);
  }

  /* ---------- Public Sync, Theme Re-render & Event Setup ---------- */

  function syncAll(state) {
    syncTrainWorkspace(state);
    syncResultsWorkspace(state);
    syncComparisonWorkspace(state);
    syncPredictionsWorkspace(state);
  }

  function rerenderActiveCharts(state) {
    if (state.singleResult) renderSingleResultsCharts(state.singleResult);
    if (state.allResult) renderComparisonCharts(state.allResult);
    if (state.lastPrediction) renderPredictionCard(state.lastPrediction);
  }

  function setupHandlers() {
    const modeSingleBtn = document.getElementById("mode-btn-single");
    const modeAllBtn = document.getElementById("mode-btn-all");
    const modelSelect = document.getElementById("model-select");
    const modelHint = document.getElementById("model-description-hint");
    const testSizeInput = document.getElementById("test-size-input");
    const trainBtn = document.getElementById("train-submit-btn");
    const sourceSelect = document.getElementById("predict-source-select");
    const inferenceForm = document.getElementById("inference-form");
    const fillBtn = document.getElementById("inference-fill-defaults-btn");
    const clearBtn = document.getElementById("inference-clear-btn");
    const predictBtn = document.getElementById("predict-submit-btn");

    modeSingleBtn?.addEventListener("click", () => {
      window.StateStore.setTrainingMode("single");
    });

    modeAllBtn?.addEventListener("click", () => {
      window.StateStore.setTrainingMode("all");
    });

    modelSelect?.addEventListener("change", () => {
      const opt = modelSelect.options[modelSelect.selectedIndex];
      if (modelHint) modelHint.textContent = opt?.dataset?.description || "";
    });

    testSizeInput?.addEventListener("input", () => {
      window.StateStore.setTestSize(Number(testSizeInput.value));
    });

    trainBtn?.addEventListener("click", async () => {
      const state = window.StateStore.getState();
      if (!state.dataset || !state.targetAnalysis || state.isTraining) return;

      const errEl = document.getElementById("training-error");
      if (errEl) {
        errEl.textContent = "";
        errEl.hidden = true;
      }

      window.StateStore.setIsTraining(true);
      try {
        if (state.trainingMode === "single") {
          const modelKey = modelSelect?.value;
          if (!modelKey) {
            throw new Error("Please select an estimator first.");
          }
          const response = await window.ApiClient.trainSingleModel({
            dataset_id: state.dataset.datasetId,
            target_column: state.targetAnalysis.target_column,
            task_type: state.targetAnalysis.selected_task,
            model_key: modelKey,
            test_size: state.testSize,
          });
          window.StateStore.setSingleTrainingResult(response);
          window.WorkspaceRouter.navigate("results", true);
        } else {
          const response = await window.ApiClient.trainAllModels({
            dataset_id: state.dataset.datasetId,
            target_column: state.targetAnalysis.target_column,
            task_type: state.targetAnalysis.selected_task,
            test_size: state.testSize,
          });
          window.StateStore.setAllTrainingResult(response);
          window.WorkspaceRouter.navigate("comparison", true);
        }
      } catch (error) {
        if (errEl) {
          errEl.textContent = error.message;
          errEl.hidden = false;
        }
      } finally {
        window.StateStore.setIsTraining(false);
      }
    });

    sourceSelect?.addEventListener("change", () => {
      window.StateStore.setActivePredictionSource(sourceSelect.value);
    });

    fillBtn?.addEventListener("click", () => {
      const errEl = document.getElementById("inference-error");
      if (errEl) errEl.hidden = true;
      fillInferenceDefaults();
    });

    clearBtn?.addEventListener("click", () => {
      const errEl = document.getElementById("inference-error");
      if (errEl) errEl.hidden = true;
      clearInferenceForm();
    });

    inferenceForm?.addEventListener("submit", async (event) => {
      event.preventDefault();
      const state = window.StateStore.getState();
      const errEl = document.getElementById("inference-error");
      if (errEl) {
        errEl.textContent = "";
        errEl.hidden = true;
      }

      if (!state.activeModel?.modelId) {
        if (errEl) {
          errEl.textContent = "Please train a model first.";
          errEl.hidden = false;
        }
        return;
      }

      predictBtn.disabled = true;
      predictBtn.textContent = "Predicting...";

      try {
        const features = collectInferenceFeatures();
        const result = await window.ApiClient.predictSingleRow(
          state.activeModel.modelId,
          features
        );
        window.StateStore.setLastPrediction(result);
      } catch (error) {
        if (errEl) {
          errEl.textContent = error.message;
          errEl.hidden = false;
        }
      } finally {
        predictBtn.disabled = false;
        predictBtn.textContent = "Run Prediction";
      }
    });
  }

  return {
    ensureModelsLoaded,
    syncAll,
    rerenderActiveCharts,
    setupHandlers,
    formatMetricValue,
    formatMetricLabel,
  };
})();

window.WorkspaceViews = WorkspaceViews;
