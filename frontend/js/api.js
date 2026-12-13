/**
 * Centralized HTTP API client for ML Dashboard backend endpoints.
 */
const ApiClient = (() => {
  async function extractErrorMessage(response) {
    try {
      const payload = await response.json();
      if (payload && payload.message) {
        return payload.message;
      }
      if (payload && payload.detail) {
        return typeof payload.detail === "string"
          ? payload.detail
          : JSON.stringify(payload.detail);
      }
    } catch {
      // Fallback to HTTP status text
    }
    return `Request failed with status ${response.status}.`;
  }

  async function requestJson(url, options = {}) {
    const response = await fetch(url, options);
    if (!response.ok) {
      const message = await extractErrorMessage(response);
      throw new Error(message);
    }
    return response.json();
  }

  function checkHealth() {
    return requestJson("/health", { method: "GET" });
  }

  function uploadDataset(file) {
    const formData = new FormData();
    formData.append("file", file);
    return requestJson("/api/datasets/upload", {
      method: "POST",
      body: formData,
    });
  }

  function analyzeTarget(datasetId, targetColumn, taskTypeOverride = null) {
    const body = { target_column: targetColumn };
    if (taskTypeOverride !== null) {
      body.task_type_override = taskTypeOverride;
    }
    return requestJson(`/api/datasets/${encodeURIComponent(datasetId)}/target`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  }

  function fetchModels(taskType) {
    const query = taskType ? `?task_type=${encodeURIComponent(taskType)}` : "";
    return requestJson(`/api/models${query}`, { method: "GET" });
  }

  function fetchModelMetadata(modelId) {
    return requestJson(`/api/models/${encodeURIComponent(modelId)}`, {
      method: "GET",
    });
  }

  function trainSingleModel(payload) {
    return requestJson("/api/train/single", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  }

  function trainAllModels(payload) {
    return requestJson("/api/train/all", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  }

  function predictSingleRow(modelId, features) {
    return requestJson("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_id: modelId, features }),
    });
  }

  return {
    checkHealth,
    uploadDataset,
    analyzeTarget,
    fetchModels,
    fetchModelMetadata,
    trainSingleModel,
    trainAllModels,
    predictSingleRow,
  };
})();

window.ApiClient = ApiClient;
