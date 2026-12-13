/**
 * Stage 7 Frontend Controller:
 * Persistent Shell + Theme + Workspace 1 (Overview) + Workspace 2 (Dataset & Target).
 */

function showAlert(elementId, message) {
  const el = document.getElementById(elementId);
  if (!el) return;
  el.textContent = message;
  el.hidden = false;
}

function clearAlert(elementId) {
  const el = document.getElementById(elementId);
  if (!el) return;
  el.textContent = "";
  el.hidden = true;
}

function renderWarningsList(elementId, titleText, warnings) {
  const container = document.getElementById(elementId);
  if (!container) return;
  container.innerHTML = "";

  if (!warnings || warnings.length === 0) {
    container.hidden = true;
    return;
  }

  const title = document.createElement("strong");
  title.textContent = titleText;
  const list = document.createElement("ul");
  for (const warn of warnings) {
    const li = document.createElement("li");
    li.textContent = warn;
    list.appendChild(li);
  }
  container.appendChild(title);
  container.appendChild(list);
  container.hidden = false;
}

function formatCellValue(value) {
  if (value === null || value === undefined) return "null";
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}

async function initHealthCheck() {
  const pill = document.getElementById("health-status");
  if (!pill) return;
  const textNode = pill.querySelector(".status-text");

  try {
    const payload = await window.ApiClient.checkHealth();
    if (payload && payload.status === "ok") {
      pill.classList.remove("is-error");
      pill.classList.add("is-ok");
      if (textNode) textNode.textContent = "API Online";
      return;
    }
    throw new Error("Unexpected health response");
  } catch (error) {
    pill.classList.remove("is-ok");
    pill.classList.add("is-error");
    if (textNode) textNode.textContent = "API Offline";
    console.error("Health check failed:", error);
  }
}

/* ---------- Shell & Overview Sync ---------- */

function syncThemeButton(theme) {
  const label = document.getElementById("theme-toggle-label");
  const icon = document.getElementById("theme-toggle-icon");
  if (label) {
    label.textContent = theme === "dark" ? "Light" : "Dark";
  }
  if (icon) {
    icon.textContent = theme === "dark" ? "☀" : "◐";
  }
}

function syncSidebarAndOverview(state) {
  syncThemeButton(state.theme);

  const ds = state.dataset;
  const ta = state.targetAnalysis;
  const activeModel = state.activeModel;

  // Sidebar status footer & nav pills
  const dsPill = document.getElementById("nav-pill-dataset");
  const resPill = document.getElementById("nav-pill-results");
  const cmpPill = document.getElementById("nav-pill-comparison");
  const predPill = document.getElementById("nav-pill-predictions");

  if (dsPill) {
    dsPill.textContent = ds ? `${ds.rowCount}r` : "Empty";
    dsPill.classList.toggle("is-ready", Boolean(ds));
  }
  if (resPill) {
    resPill.textContent = state.singleResult ? "Ready" : "—";
    resPill.classList.toggle("is-ready", Boolean(state.singleResult));
  }
  if (cmpPill) {
    cmpPill.textContent = state.allResult ? "Ready" : "—";
    cmpPill.classList.toggle("is-ready", Boolean(state.allResult));
  }
  if (predPill) {
    predPill.textContent = activeModel ? "Ready" : "—";
    predPill.classList.toggle("is-ready", Boolean(activeModel));
  }

  document.getElementById("sidebar-dataset-name").textContent = ds ? ds.filename : "None";
  document.getElementById("sidebar-target-task").textContent = ta
    ? `${ta.target_column} (${ta.selected_task})`
    : "—";
  document.getElementById("sidebar-active-model").textContent = activeModel
    ? activeModel.modelName
    : "None";

  // Workspace 1: Overview Active Dataset card
  const ovDsEmpty = document.getElementById("overview-dataset-empty");
  const ovDsDetails = document.getElementById("overview-dataset-details");
  if (ds) {
    ovDsEmpty.hidden = true;
    ovDsDetails.hidden = false;
    document.getElementById("ov-ds-name").textContent = ds.filename;
    document.getElementById("ov-ds-shape").textContent = `${ds.rowCount} rows × ${ds.columnCount} cols`;
    document.getElementById("ov-ds-target").textContent = ta ? ta.target_column : ds.defaultTarget;
    document.getElementById("ov-ds-task").textContent = ta
      ? `${ta.selected_task === "classification" ? "Classification" : "Regression"}${
          ta.is_overridden ? " (Manual Override)" : " (Auto-Suggested)"
        }`
      : "—";
  } else {
    ovDsEmpty.hidden = false;
    ovDsDetails.hidden = true;
  }

  // Workspace 1: Overview Active Model card
  const ovModelEmpty = document.getElementById("overview-model-empty");
  const ovModelDetails = document.getElementById("overview-model-details");
  if (activeModel) {
    ovModelEmpty.hidden = true;
    ovModelDetails.hidden = false;
    document.getElementById("ov-model-name").textContent = activeModel.modelName;
    document.getElementById("ov-model-mode").textContent = activeModel.mode;
    document.getElementById("ov-model-metric").textContent = activeModel.primaryMetricLabel || "—";
    document.getElementById("ov-model-id").textContent = activeModel.modelId;
  } else {
    ovModelEmpty.hidden = false;
    ovModelDetails.hidden = true;
  }

  // Workspace 1: Recent Session Activity
  const actEmpty = document.getElementById("overview-activity-empty");
  const actList = document.getElementById("overview-activity-list");
  actList.innerHTML = "";
  if (state.activityLog.length === 0) {
    actEmpty.hidden = false;
    actList.hidden = true;
  } else {
    actEmpty.hidden = true;
    actList.hidden = false;
    for (const entry of state.activityLog) {
      const li = document.createElement("li");
      li.className = "activity-item";

      const left = document.createElement("span");
      const strong = document.createElement("strong");
      strong.textContent = `${entry.title}: `;
      const desc = document.createElement("span");
      desc.textContent = entry.detail;
      left.appendChild(strong);
      left.appendChild(desc);

      const time = document.createElement("span");
      time.className = "activity-time";
      time.textContent = entry.timestamp;

      li.appendChild(left);
      li.appendChild(time);
      actList.appendChild(li);
    }
  }

  // Workspace 3 placeholder readiness copy
  const trainStatus = document.getElementById("placeholder-train-status");
  if (trainStatus) {
    if (ds && ta) {
      trainStatus.textContent =
        `Dataset '${ds.filename}' is ready (Target: '${ta.target_column}', Task: ${ta.selected_task}). ` +
        "Stage 8 will enable Single Model and All Models sequential training controls in this workspace.";
    } else {
      trainStatus.textContent =
        "Upload and configure a dataset in the Dataset workspace first, then Stage 8 will enable Single Model and All Models sequential training controls here.";
    }
  }
}

/* ---------- Workspace 2: Dataset & Target Profiling ---------- */

function renderColumnProfiles(profiles) {
  const tbody = document.querySelector("#profile-table tbody");
  if (!tbody) return;
  tbody.innerHTML = "";

  for (const col of profiles) {
    const tr = document.createElement("tr");
    const cells = [
      col.name,
      col.semantic_type,
      col.dtype,
      `${col.missing_count} (${col.missing_pct}%)`,
      String(col.unique_count),
      (col.sample_values || []).map(formatCellValue).join(", ") || "—",
    ];
    for (const text of cells) {
      const td = document.createElement("td");
      td.textContent = text;
      tr.appendChild(td);
    }
    tbody.appendChild(tr);
  }
}

function renderPreviewTable(columns, previewRows) {
  const thead = document.querySelector("#preview-table thead");
  const tbody = document.querySelector("#preview-table tbody");
  if (!thead || !tbody) return;

  thead.innerHTML = "";
  tbody.innerHTML = "";

  const headerRow = document.createElement("tr");
  for (const col of columns) {
    const th = document.createElement("th");
    th.textContent = col;
    headerRow.appendChild(th);
  }
  thead.appendChild(headerRow);

  for (const row of previewRows) {
    const tr = document.createElement("tr");
    for (const col of columns) {
      const td = document.createElement("td");
      td.textContent = formatCellValue(row[col]);
      tr.appendChild(td);
    }
    tbody.appendChild(tr);
  }
}

function renderTargetDiagnostics(analysis) {
  const statsContainer = document.getElementById("target-stats");
  if (!statsContainer) return;

  statsContainer.innerHTML = "";
  const chips = [
    `Non-null: ${analysis.non_null_count}`,
    `Missing: ${analysis.missing_count}`,
    `Unique: ${analysis.unique_count}`,
  ];

  if (analysis.class_counts) {
    const classEntries = Object.entries(analysis.class_counts)
      .slice(0, 5)
      .map(([k, v]) => `${k}: ${v}`)
      .join(", ");
    chips.push(`Top classes: ${classEntries}`);
  } else if (analysis.numeric_summary) {
    const s = analysis.numeric_summary;
    chips.push(`Range: ${s.min ?? "—"} to ${s.max ?? "—"} (mean: ${s.mean ?? "—"})`);
  }

  for (const chipText of chips) {
    const span = document.createElement("span");
    span.className = "diag-chip";
    span.textContent = chipText;
    statsContainer.appendChild(span);
  }

  renderWarningsList("target-warnings", "Target Data Warnings:", analysis.warnings);
}

function renderTargetControls(analysis) {
  const suggestedBadge = document.getElementById("suggested-task-badge");
  const overrideBadge = document.getElementById("override-badge");
  const reasonEl = document.getElementById("suggestion-reason");
  const clsBtn = document.getElementById("task-btn-classification");
  const regBtn = document.getElementById("task-btn-regression");

  if (suggestedBadge) {
    const label = analysis.suggested_task === "classification" ? "Classification" : "Regression";
    suggestedBadge.textContent = `Suggested: ${label}`;
  }
  if (overrideBadge) {
    overrideBadge.hidden = !analysis.is_overridden;
  }
  if (reasonEl) {
    reasonEl.textContent = analysis.suggestion_reason || "";
  }

  if (clsBtn) {
    clsBtn.classList.toggle("is-active", analysis.selected_task === "classification");
    clsBtn.disabled = !analysis.can_override_to_classification;
    clsBtn.title = analysis.override_block_reasons?.classification || "";
  }
  if (regBtn) {
    regBtn.classList.toggle("is-active", analysis.selected_task === "regression");
    regBtn.disabled = !analysis.can_override_to_regression;
    regBtn.title = analysis.override_block_reasons?.regression || "";
  }

  renderTargetDiagnostics(analysis);
}

function renderDatasetLoaded(data) {
  const totalMissing = (data.profiles || []).reduce(
    (sum, col) => sum + (col.missing_count || 0),
    0
  );
  const numCount = (data.profiles || []).filter((p) => p.semantic_type === "numeric").length;
  const catCount = (data.profiles || []).length - numCount;

  document.getElementById("kpi-filename").textContent = data.filename;
  document.getElementById("kpi-rows").textContent = String(data.row_count);
  document.getElementById("kpi-cols").textContent = String(data.column_count);
  document.getElementById("kpi-missing-cells").textContent = String(totalMissing);
  document.getElementById("kpi-type-split").textContent = `${numCount} num / ${catCount} cat`;

  renderColumnProfiles(data.profiles || []);
  renderPreviewTable(data.columns || [], data.preview_rows || []);

  const select = document.getElementById("target-column-select");
  select.innerHTML = "";
  for (const col of data.columns || []) {
    const option = document.createElement("option");
    option.value = col;
    option.textContent = col === data.default_target ? `${col} (default)` : col;
    select.appendChild(option);
  }
  select.value = data.default_target;

  document.getElementById("dataset-loaded-region").hidden = false;
  clearAlert("target-error");
  renderTargetControls(data.target_analysis);
}

async function requestTargetAnalysis(targetColumn, taskOverride = null) {
  const { dataset } = window.StateStore.getState();
  if (!dataset?.datasetId) return;
  clearAlert("target-error");

  try {
    const analysis = await window.ApiClient.analyzeTarget(
      dataset.datasetId,
      targetColumn,
      taskOverride
    );
    window.StateStore.setTargetAnalysis(analysis, true);
    renderTargetControls(analysis);
  } catch (error) {
    showAlert("target-error", error.message);
  }
}

function setupDatasetWorkspaceHandlers() {
  const form = document.getElementById("upload-form");
  const fileInput = document.getElementById("dataset-file-input");
  const dropzone = document.getElementById("upload-dropzone");
  const fileLabel = document.getElementById("selected-file-label");
  const submitBtn = document.getElementById("upload-submit-btn");
  const uploadSpinner = document.getElementById("upload-spinner");
  const uploadBtnLabel = document.getElementById("upload-btn-label");
  const targetSelect = document.getElementById("target-column-select");
  const clsBtn = document.getElementById("task-btn-classification");
  const regBtn = document.getElementById("task-btn-regression");
  const tabBtns = document.querySelectorAll("[data-dataset-tab]");

  if (!form || !fileInput || !dropzone || !submitBtn) return;

  function updateSelectedFile(file) {
    if (file) {
      fileLabel.textContent = `Selected: ${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
      submitBtn.disabled = false;
    } else {
      fileLabel.textContent = "Supported formats: .csv, .xlsx (max 50 MB by default)";
      submitBtn.disabled = true;
    }
  }

  fileInput.addEventListener("change", () => {
    clearAlert("upload-error");
    updateSelectedFile(fileInput.files[0] || null);
  });

  dropzone.addEventListener("dragover", (event) => {
    event.preventDefault();
    dropzone.classList.add("is-dragover");
  });

  dropzone.addEventListener("dragleave", () => {
    dropzone.classList.remove("is-dragover");
  });

  dropzone.addEventListener("drop", (event) => {
    event.preventDefault();
    dropzone.classList.remove("is-dragover");
    clearAlert("upload-error");
    const files = event.dataTransfer?.files;
    if (files && files.length > 0) {
      fileInput.files = files;
      updateSelectedFile(files[0]);
    }
  });

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const file = fileInput.files[0];
    if (!file) {
      showAlert("upload-error", "Please choose a CSV or Excel file first.");
      return;
    }

    clearAlert("upload-error");
    submitBtn.disabled = true;
    if (uploadSpinner) uploadSpinner.hidden = false;
    if (uploadBtnLabel) uploadBtnLabel.textContent = "Uploading & Profiling...";

    try {
      const data = await window.ApiClient.uploadDataset(file);
      window.StateStore.setDatasetUpload(data);
      renderDatasetLoaded(data);
    } catch (error) {
      showAlert("upload-error", error.message);
    } finally {
      submitBtn.disabled = false;
      if (uploadSpinner) uploadSpinner.hidden = true;
      if (uploadBtnLabel) uploadBtnLabel.textContent = "Upload & Profile Dataset";
    }
  });

  targetSelect?.addEventListener("change", () => {
    requestTargetAnalysis(targetSelect.value, null);
  });

  clsBtn?.addEventListener("click", () => {
    const { targetAnalysis } = window.StateStore.getState();
    if (targetAnalysis?.target_column) {
      requestTargetAnalysis(targetAnalysis.target_column, "classification");
    }
  });

  regBtn?.addEventListener("click", () => {
    const { targetAnalysis } = window.StateStore.getState();
    if (targetAnalysis?.target_column) {
      requestTargetAnalysis(targetAnalysis.target_column, "regression");
    }
  });

  // Dataset inspection tabs (Column Profiling vs Sample Data Preview)
  tabBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const activeTab = btn.getAttribute("data-dataset-tab");
      tabBtns.forEach((other) => {
        const selected = other.getAttribute("data-dataset-tab") === activeTab;
        other.classList.toggle("is-active", selected);
        other.setAttribute("aria-selected", selected ? "true" : "false");
      });
      document.getElementById("tab-panel-profiles").hidden = activeTab !== "profiles";
      document.getElementById("tab-panel-preview").hidden = activeTab !== "preview";
    });
  });
}

document.addEventListener("DOMContentLoaded", () => {
  window.StateStore.subscribe(syncSidebarAndOverview);
  syncSidebarAndOverview(window.StateStore.getState());

  document.getElementById("theme-toggle-btn")?.addEventListener("click", () => {
    window.StateStore.toggleTheme();
  });

  window.WorkspaceRouter.init();
  initHealthCheck();
  setupDatasetWorkspaceHandlers();
});
