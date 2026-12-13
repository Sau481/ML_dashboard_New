/**
 * Frontend bootstrap, dataset upload, profiling preview, and target/task selection.
 */
const AppState = {
  datasetId: null,
  columns: [],
  targetColumn: null,
  taskType: null,
  suggestedTask: null,
};

async function checkBackendHealth() {
  const pill = document.getElementById("health-status");
  if (!pill) return;

  const textNode = pill.querySelector(".status-text");

  try {
    const response = await fetch("/health", { method: "GET" });
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    const payload = await response.json();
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

async function extractErrorMessage(response) {
  try {
    const payload = await response.json();
    if (payload && payload.message) {
      return payload.message;
    }
    if (payload && payload.detail) {
      return typeof payload.detail === "string" ? payload.detail : JSON.stringify(payload.detail);
    }
  } catch {
    // Fallback to HTTP status
  }
  return `Request failed with status ${response.status}.`;
}

function formatCellValue(value) {
  if (value === null || value === undefined) return "null";
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}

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
  const warningsContainer = document.getElementById("target-warnings");
  if (!statsContainer || !warningsContainer) return;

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

  warningsContainer.innerHTML = "";
  if (analysis.warnings && analysis.warnings.length > 0) {
    const title = document.createElement("strong");
    title.textContent = "Target Data Warnings:";
    const list = document.createElement("ul");
    for (const warn of analysis.warnings) {
      const li = document.createElement("li");
      li.textContent = warn;
      list.appendChild(li);
    }
    warningsContainer.appendChild(title);
    warningsContainer.appendChild(list);
    warningsContainer.hidden = false;
  } else {
    warningsContainer.hidden = true;
  }
}

function renderTargetAnalysis(analysis) {
  AppState.targetColumn = analysis.target_column;
  AppState.taskType = analysis.selected_task;
  AppState.suggestedTask = analysis.suggested_task;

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

function renderUploadSuccess(data) {
  AppState.datasetId = data.dataset_id;
  AppState.columns = data.columns;

  document.getElementById("kpi-filename").textContent = data.filename;
  document.getElementById("kpi-rows").textContent = String(data.row_count);
  document.getElementById("kpi-cols").textContent = String(data.column_count);
  document.getElementById("kpi-default-target").textContent = data.default_target;

  renderColumnProfiles(data.profiles);
  renderPreviewTable(data.columns, data.preview_rows);

  document.getElementById("dataset-overview").hidden = false;

  const select = document.getElementById("target-column-select");
  select.innerHTML = "";
  for (const col of data.columns) {
    const option = document.createElement("option");
    option.value = col;
    option.textContent = col === data.default_target ? `${col} (default)` : col;
    select.appendChild(option);
  }
  select.value = data.default_target;

  document.getElementById("target-placeholder").hidden = true;
  document.getElementById("target-config-panel").hidden = false;
  clearAlert("target-error");
  renderTargetAnalysis(data.target_analysis);
}

async function requestTargetAnalysis(targetColumn, taskOverride = null) {
  if (!AppState.datasetId) return;
  clearAlert("target-error");

  const body = { target_column: targetColumn };
  if (taskOverride !== null) {
    body.task_type_override = taskOverride;
  }

  try {
    const response = await fetch(`/api/datasets/${encodeURIComponent(AppState.datasetId)}/target`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!response.ok) {
      const msg = await extractErrorMessage(response);
      showAlert("target-error", msg);
      return;
    }
    const analysis = await response.json();
    renderTargetAnalysis(analysis);
  } catch (error) {
    showAlert("target-error", `Failed to analyze target column: ${error.message}`);
  }
}

function setupUploadAndTargetHandlers() {
  const form = document.getElementById("upload-form");
  const fileInput = document.getElementById("dataset-file-input");
  const dropzone = document.getElementById("upload-dropzone");
  const fileLabel = document.getElementById("selected-file-label");
  const submitBtn = document.getElementById("upload-submit-btn");
  const targetSelect = document.getElementById("target-column-select");
  const clsBtn = document.getElementById("task-btn-classification");
  const regBtn = document.getElementById("task-btn-regression");

  if (!form || !fileInput || !dropzone || !submitBtn) return;

  function updateSelectedFile(file) {
    if (file) {
      fileLabel.textContent = `Selected: ${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
      submitBtn.disabled = false;
    } else {
      fileLabel.textContent = "Supported: .csv, .xlsx, .xls";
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
    submitBtn.textContent = "Uploading...";

    try {
      const formData = new FormData();
      formData.append("file", file);
      const response = await fetch("/api/datasets/upload", {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        const msg = await extractErrorMessage(response);
        showAlert("upload-error", msg);
        return;
      }

      const data = await response.json();
      renderUploadSuccess(data);
    } catch (error) {
      showAlert("upload-error", `Upload failed: ${error.message}`);
    } finally {
      submitBtn.disabled = false;
      submitBtn.textContent = "Upload & Profile Dataset";
    }
  });

  targetSelect?.addEventListener("change", () => {
    requestTargetAnalysis(targetSelect.value, null);
  });

  clsBtn?.addEventListener("click", () => {
    if (AppState.targetColumn) {
      requestTargetAnalysis(AppState.targetColumn, "classification");
    }
  });

  regBtn?.addEventListener("click", () => {
    if (AppState.targetColumn) {
      requestTargetAnalysis(AppState.targetColumn, "regression");
    }
  });
}

document.addEventListener("DOMContentLoaded", () => {
  checkBackendHealth();
  setupUploadAndTargetHandlers();
});
