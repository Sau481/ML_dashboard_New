/**
 * Centralized Chart.js instance registry and lifecycle helper.
 * Ensures existing chart instances are destroyed before re-rendering
 * on any canvas to prevent canvas-reuse errors and memory leaks.
 */
const ChartRegistry = (() => {
  /** @type {Map<string, import("chart.js").Chart>} */
  const instances = new Map();

  /**
   * Destroy an existing chart instance for a given canvas ID, if present.
   * @param {string} canvasId
   */
  function destroyChart(canvasId) {
    const existing = instances.get(canvasId);
    if (existing) {
      existing.destroy();
      instances.delete(canvasId);
    }
  }

  /**
   * Destroy all tracked chart instances (e.g., when resetting or switching modes).
   */
  function destroyAllCharts() {
    for (const chart of instances.values()) {
      chart.destroy();
    }
    instances.clear();
  }

  /**
   * Render a Chart.js chart safely on the target canvas element.
   * @param {string} canvasId
   * @param {object} config
   * @returns {import("chart.js").Chart | null}
   */
  function renderChart(canvasId, config) {
    if (typeof window.Chart === "undefined") {
      console.warn("Chart.js is not loaded yet.");
      return null;
    }

    const canvas = document.getElementById(canvasId);
    if (!(canvas instanceof HTMLCanvasElement)) {
      console.warn(`Canvas element '${canvasId}' not found.`);
      return null;
    }

    destroyChart(canvasId);
    const chart = new window.Chart(canvas, config);
    instances.set(canvasId, chart);
    return chart;
  }

  return {
    renderChart,
    destroyChart,
    destroyAllCharts,
  };
})();

window.ChartRegistry = ChartRegistry;
