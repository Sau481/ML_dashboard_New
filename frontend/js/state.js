/**
 * Centralized application state store for ML Dashboard workspaces.
 * Preserves dataset profile, target/task config, Single/All trained results,
 * active inference model, in-session activity history, and light/dark UI theme.
 */
const StateStore = (() => {
  const THEME_STORAGE_KEY = "ml_dashboard_theme";
  const listeners = new Set();

  function loadInitialTheme() {
    try {
      const saved = window.localStorage.getItem(THEME_STORAGE_KEY);
      if (saved === "dark" || saved === "light") {
        return saved;
      }
    } catch {
      // Ignore storage access restrictions
    }
    return "light";
  }

  const state = {
    theme: loadInitialTheme(),
    activeWorkspace: "overview",
    dataset: null,
    targetAnalysis: null,
    modelsByTask: { classification: [], regression: [] },
    trainingMode: "single",
    testSize: 0.2,
    isTraining: false,
    singleResult: null,
    allResult: null,
    singleModelChoice: null,
    allBestModelChoice: null,
    activeModel: null,
    lastPrediction: null,
    activityLog: [],
  };

  function notify() {
    for (const listener of listeners) {
      try {
        listener(state);
      } catch (err) {
        console.error("State subscriber error:", err);
      }
    }
  }

  function subscribe(listener) {
    listeners.add(listener);
    return () => listeners.delete(listener);
  }

  function getState() {
    return state;
  }

  function setTheme(theme) {
    const normalized = theme === "dark" ? "dark" : "light";
    state.theme = normalized;
    document.documentElement.setAttribute("data-theme", normalized);
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, normalized);
    } catch {
      // Ignore storage errors
    }
    notify();
  }

  function toggleTheme() {
    setTheme(state.theme === "dark" ? "light" : "dark");
  }

  function recordActivity(title, detail) {
    const timestamp = new Date().toLocaleTimeString([], {
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
    state.activityLog.unshift({ title, detail, timestamp });
    if (state.activityLog.length > 20) {
      state.activityLog.length = 20;
    }
  }

  function _clearTrainingAndPredictionState() {
    state.singleResult = null;
    state.allResult = null;
    state.singleModelChoice = null;
    state.allBestModelChoice = null;
    state.activeModel = null;
    state.lastPrediction = null;
  }

  function setDatasetUpload(uploadResponse) {
    state.dataset = {
      datasetId: uploadResponse.dataset_id,
      filename: uploadResponse.filename,
      rowCount: uploadResponse.row_count,
      columnCount: uploadResponse.column_count,
      columns: uploadResponse.columns || [],
      defaultTarget: uploadResponse.default_target,
      profiles: uploadResponse.profiles || [],
      previewRows: uploadResponse.preview_rows || [],
    };
    state.targetAnalysis = uploadResponse.target_analysis || null;
    _clearTrainingAndPredictionState();

    const target = state.targetAnalysis?.target_column || uploadResponse.default_target;
    const task = state.targetAnalysis?.selected_task || "—";
    recordActivity(
      "Dataset Uploaded",
      `${uploadResponse.filename} (${uploadResponse.row_count}×${uploadResponse.column_count}) · Target: ${target} (${task})`
    );
    notify();
  }

  function setTargetAnalysis(analysis, isUserAction = true) {
    state.targetAnalysis = analysis;
    _clearTrainingAndPredictionState();

    if (isUserAction && analysis) {
      const modeTag = analysis.is_overridden ? "manual override" : "auto-suggested";
      recordActivity(
        "Target Updated",
        `Target '${analysis.target_column}' → ${analysis.selected_task} (${modeTag})`
      );
    }
    notify();
  }

  function setModelsForTask(taskType, models) {
    state.modelsByTask[taskType] = models || [];
    notify();
  }

  function setTrainingMode(mode) {
    state.trainingMode = mode === "all" ? "all" : "single";
    notify();
  }

  function setTestSize(value) {
    state.testSize = value;
    notify();
  }

  function setIsTraining(flag) {
    state.isTraining = Boolean(flag);
    notify();
  }

  function _formatScoreSummary(metricName, score) {
    if (score === null || score === undefined || !Number.isFinite(score)) {
      return `${metricName}: N/A`;
    }
    const pctMetrics = new Set([
      "accuracy",
      "f1_weighted",
      "precision_weighted",
      "recall_weighted",
      "f1_macro",
      "roc_auc",
    ]);
    const formatted = pctMetrics.has(metricName)
      ? `${(score * 100).toFixed(2)}%`
      : score.toFixed(4);
    return `${metricName}: ${formatted}`;
  }

  function setSingleTrainingResult(response) {
    state.singleResult = response;
    const ev = response.evaluation;
    const choice = {
      sourceKey: "single",
      modelId: response.model_id,
      modelKey: ev.model_key,
      modelName: ev.model_name,
      mode: "Single Model",
      taskType: response.task_type,
      targetColumn: response.target_column,
      featureSchema: response.feature_schema || [],
      primaryMetricName: ev.primary_metric_name,
      primaryScore: ev.primary_score,
      primaryMetricLabel: _formatScoreSummary(ev.primary_metric_name, ev.primary_score),
    };
    state.singleModelChoice = choice;
    state.activeModel = choice;
    state.lastPrediction = null;

    const sec = typeof ev.training_time_sec === "number" ? `${ev.training_time_sec.toFixed(3)}s` : `${ev.train_duration_ms}ms`;
    recordActivity(
      "Single Model Trained",
      `${ev.model_name} · ${choice.primaryMetricLabel} (${sec})`
    );
    notify();
  }

  function setAllTrainingResult(response) {
    state.allResult = response;
    const comp = response.comparison;
    const choice = {
      sourceKey: "all_best",
      modelId: response.best_model_id,
      modelKey: comp.best_model_key,
      modelName: comp.best_model_name,
      mode: "All Models Best",
      taskType: response.task_type,
      targetColumn: response.target_column,
      featureSchema: response.feature_schema || [],
      primaryMetricName: comp.primary_metric_name,
      primaryScore: comp.best_model_score,
      primaryMetricLabel: _formatScoreSummary(comp.primary_metric_name, comp.best_model_score),
    };
    state.allBestModelChoice = choice;
    state.activeModel = choice;
    state.lastPrediction = null;

    const totalSec =
      typeof comp.total_training_time_sec === "number"
        ? `${comp.total_training_time_sec.toFixed(3)}s`
        : "completed";
    recordActivity(
      "All Models Compared",
      `Best: ${comp.best_model_name} · ${choice.primaryMetricLabel} (${totalSec})`
    );
    notify();
  }

  function setActivePredictionSource(sourceKey) {
    if (sourceKey === "single" && state.singleModelChoice) {
      state.activeModel = state.singleModelChoice;
      state.lastPrediction = null;
      notify();
    } else if (sourceKey === "all_best" && state.allBestModelChoice) {
      state.activeModel = state.allBestModelChoice;
      state.lastPrediction = null;
      notify();
    }
  }

  function setLastPrediction(result) {
    state.lastPrediction = result;
    if (result) {
      recordActivity(
        "Prediction Executed",
        `${result.target_column} → ${result.prediction} (${result.model_name})`
      );
    }
    notify();
  }

  function setActiveWorkspace(workspaceKey) {
    state.activeWorkspace = workspaceKey;
    notify();
  }

  document.documentElement.setAttribute("data-theme", state.theme);

  return {
    getState,
    subscribe,
    setTheme,
    toggleTheme,
    setDatasetUpload,
    setTargetAnalysis,
    setModelsForTask,
    setTrainingMode,
    setTestSize,
    setIsTraining,
    setSingleTrainingResult,
    setAllTrainingResult,
    setActivePredictionSource,
    setLastPrediction,
    setActiveWorkspace,
    recordActivity,
  };
})();

window.StateStore = StateStore;
