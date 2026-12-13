/**
 * Centralized application state store for ML Dashboard workspaces.
 * Preserves dataset profile, target/task config, trained results, active model,
 * in-session activity history, and light/dark UI theme across navigation.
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
    singleResult: null,
    allResult: null,
    activeModel: null,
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
    if (state.activityLog.length > 15) {
      state.activityLog.length = 15;
    }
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
    state.singleResult = null;
    state.allResult = null;
    state.activeModel = null;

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
    state.singleResult = null;
    state.allResult = null;
    state.activeModel = null;

    if (isUserAction && analysis) {
      const modeTag = analysis.is_overridden ? "manual override" : "auto-suggested";
      recordActivity(
        "Target Updated",
        `Target '${analysis.target_column}' → ${analysis.selected_task} (${modeTag})`
      );
    }
    notify();
  }

  function setActiveWorkspace(workspaceKey) {
    state.activeWorkspace = workspaceKey;
    notify();
  }

  // Initialize theme attribute immediately
  document.documentElement.setAttribute("data-theme", state.theme);

  return {
    getState,
    subscribe,
    setTheme,
    toggleTheme,
    setDatasetUpload,
    setTargetAnalysis,
    setActiveWorkspace,
    recordActivity,
  };
})();

window.StateStore = StateStore;
