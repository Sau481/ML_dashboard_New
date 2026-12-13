/**
 * Centralized, theme-aware Chart.js instance registry and diagnostic renderers.
 * Reads active Light/Dark CSS custom properties on every render and destroys
 * prior instances before creating new charts to prevent canvas-reuse errors.
 */
const ChartRegistry = (() => {
  /** @type {Map<string, import("chart.js").Chart>} */
  const instances = new Map();

  const SERIES = {
    blue: "#2563eb",
    blueSoft: "rgba(37, 99, 235, 0.80)",
    teal: "#0d9488",
    tealSoft: "rgba(13, 148, 136, 0.82)",
    tealFill: "rgba(13, 148, 136, 0.14)",
    amber: "#d97706",
    amberSoft: "rgba(217, 119, 6, 0.82)",
    indigo: "#4f46e5",
    indigoSoft: "rgba(79, 70, 229, 0.80)",
  };

  function getThemeTokens() {
    const isDark =
      typeof document !== "undefined" &&
      document.documentElement?.getAttribute("data-theme") === "dark";

    const fallback = isDark
      ? {
          textPrimary: "#f1f5f9",
          textSecondary: "#cbd5e1",
          textMuted: "#94a3b8",
          grid: "rgba(148, 163, 184, 0.16)",
          refLine: "#94a3b8",
          tooltipBg: "#111827",
          tooltipBorder: "#334155",
        }
      : {
          textPrimary: "#0f172a",
          textSecondary: "#475569",
          textMuted: "#64748b",
          grid: "rgba(100, 116, 139, 0.16)",
          refLine: "#475569",
          tooltipBg: "#ffffff",
          tooltipBorder: "#cbd5e1",
        };

    if (typeof window === "undefined" || typeof window.getComputedStyle !== "function" || !document.documentElement) {
      return fallback;
    }

    const styles = window.getComputedStyle(document.documentElement);
    const readVar = (name, fb) => styles.getPropertyValue(name).trim() || fb;

    return {
      textPrimary: readVar("--text-primary", fallback.textPrimary),
      textSecondary: readVar("--text-secondary", fallback.textSecondary),
      textMuted: readVar("--text-muted", fallback.textMuted),
      grid: fallback.grid,
      refLine: readVar("--text-muted", fallback.refLine),
      tooltipBg: readVar("--bg-surface", fallback.tooltipBg),
      tooltipBorder: readVar("--border-strong", fallback.tooltipBorder),
    };
  }

  function buildCommonPlugins(theme, extraPlugins = {}) {
    return {
      legend: {
        labels: { color: theme.textSecondary },
        ...(extraPlugins.legend || {}),
      },
      tooltip: {
        backgroundColor: theme.tooltipBg,
        titleColor: theme.textPrimary,
        bodyColor: theme.textSecondary,
        borderColor: theme.tooltipBorder,
        borderWidth: 1,
        ...(extraPlugins.tooltip || {}),
      },
    };
  }

  function destroyChart(canvasId) {
    const existing = instances.get(canvasId);
    if (existing) {
      existing.destroy();
      instances.delete(canvasId);
    }
  }

  function destroyAllCharts() {
    for (const chart of instances.values()) {
      chart.destroy();
    }
    instances.clear();
  }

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

  function truncateLabel(label, maxLen = 20) {
    const text = String(label ?? "");
    return text.length > maxLen ? `${text.slice(0, maxLen - 1)}…` : text;
  }

  function renderPerClassMetrics(canvasId, classMetrics) {
    if (!classMetrics || !Array.isArray(classMetrics.labels) || classMetrics.labels.length === 0) {
      return null;
    }
    const theme = getThemeTokens();
    const labels = classMetrics.labels.map((l) => truncateLabel(l, 16));
    return renderChart(canvasId, {
      type: "bar",
      data: {
        labels,
        datasets: [
          {
            label: "Precision",
            data: classMetrics.precision,
            backgroundColor: SERIES.blueSoft,
            borderRadius: 4,
          },
          {
            label: "Recall",
            data: classMetrics.recall,
            backgroundColor: SERIES.tealSoft,
            borderRadius: 4,
          },
          {
            label: "F1-Score",
            data: classMetrics.f1,
            backgroundColor: SERIES.indigoSoft,
            borderRadius: 4,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          y: {
            min: 0,
            max: 1,
            ticks: { color: theme.textMuted },
            title: { display: true, text: "Score (0 to 1)", color: theme.textSecondary },
            grid: { color: theme.grid },
          },
          x: {
            ticks: { color: theme.textMuted },
            title: { display: true, text: "Class Label", color: theme.textSecondary },
            grid: { display: false },
          },
        },
        plugins: buildCommonPlugins(theme, {
          tooltip: {
            callbacks: {
              title: (items) => {
                const idx = items[0]?.dataIndex ?? 0;
                const support = classMetrics.support?.[idx];
                const rawLabel = classMetrics.labels[idx];
                return support !== undefined ? `${rawLabel} (support: ${support})` : rawLabel;
              },
            },
          },
        }),
      },
    });
  }

  function renderRocCurve(canvasId, rocCurve) {
    if (!rocCurve || !Array.isArray(rocCurve.fpr) || !Array.isArray(rocCurve.tpr)) {
      return null;
    }
    const theme = getThemeTokens();
    const points = rocCurve.fpr.map((fprVal, idx) => ({
      x: fprVal,
      y: rocCurve.tpr[idx],
    }));
    const aucLabel =
      typeof rocCurve.auc === "number" ? `ROC Curve (AUC = ${rocCurve.auc.toFixed(4)})` : "ROC Curve";

    return renderChart(canvasId, {
      type: "line",
      data: {
        datasets: [
          {
            label: aucLabel,
            data: points,
            borderColor: SERIES.teal,
            backgroundColor: SERIES.tealFill,
            borderWidth: 2.5,
            pointRadius: 2,
            fill: true,
            tension: 0.1,
          },
          {
            label: "Random Chance (y = x)",
            data: [
              { x: 0, y: 0 },
              { x: 1, y: 1 },
            ],
            borderColor: theme.refLine,
            borderWidth: 1.5,
            borderDash: [6, 6],
            pointRadius: 0,
            fill: false,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: {
            type: "linear",
            min: 0,
            max: 1,
            ticks: { color: theme.textMuted },
            title: { display: true, text: "False Positive Rate (FPR)", color: theme.textSecondary },
            grid: { color: theme.grid },
          },
          y: {
            type: "linear",
            min: 0,
            max: 1,
            ticks: { color: theme.textMuted },
            title: { display: true, text: "True Positive Rate (TPR)", color: theme.textSecondary },
            grid: { color: theme.grid },
          },
        },
        plugins: buildCommonPlugins(theme),
      },
    });
  }

  function renderFeatureImportance(canvasId, featureImportance) {
    if (
      !featureImportance ||
      !Array.isArray(featureImportance.features) ||
      featureImportance.features.length === 0
    ) {
      return null;
    }
    const theme = getThemeTokens();
    const labels = featureImportance.features.map((f) => truncateLabel(f, 24));
    return renderChart(canvasId, {
      type: "bar",
      data: {
        labels,
        datasets: [
          {
            label: "Importance / |Coefficient|",
            data: featureImportance.importances,
            backgroundColor: SERIES.indigoSoft,
            borderRadius: 4,
          },
        ],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: {
            beginAtZero: true,
            ticks: { color: theme.textMuted },
            title: { display: true, text: "Relative Magnitude", color: theme.textSecondary },
            grid: { color: theme.grid },
          },
          y: {
            ticks: { color: theme.textSecondary },
            grid: { display: false },
          },
        },
        plugins: buildCommonPlugins(theme, {
          legend: { display: false },
          tooltip: {
            callbacks: {
              title: (items) => {
                const idx = items[0]?.dataIndex ?? 0;
                return featureImportance.features[idx] ?? "";
              },
            },
          },
        }),
      },
    });
  }

  function renderActualVsPredicted(canvasId, payload) {
    const points = payload?.points || [];
    if (points.length === 0) return null;

    const theme = getThemeTokens();
    const coords = points.flatMap((p) => [p.x, p.y]).filter((v) => typeof v === "number");
    const rawMin = Math.min(...coords);
    const rawMax = Math.max(...coords);
    const span = rawMax - rawMin || 1;
    const pad = span * 0.05;
    const minBound = Number((rawMin - pad).toFixed(4));
    const maxBound = Number((rawMax + pad).toFixed(4));

    return renderChart(canvasId, {
      type: "scatter",
      data: {
        datasets: [
          {
            label: "Test Observations",
            data: points,
            backgroundColor: SERIES.blueSoft,
            pointRadius: 4,
          },
          {
            label: "Ideal Fit (y = x)",
            type: "line",
            data: [
              { x: minBound, y: minBound },
              { x: maxBound, y: maxBound },
            ],
            borderColor: theme.refLine,
            borderWidth: 1.5,
            borderDash: [6, 6],
            pointRadius: 0,
            fill: false,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: {
            type: "linear",
            min: minBound,
            max: maxBound,
            ticks: { color: theme.textMuted },
            title: { display: true, text: "Actual Target Value", color: theme.textSecondary },
            grid: { color: theme.grid },
          },
          y: {
            type: "linear",
            min: minBound,
            max: maxBound,
            ticks: { color: theme.textMuted },
            title: { display: true, text: "Predicted Value", color: theme.textSecondary },
            grid: { color: theme.grid },
          },
        },
        plugins: buildCommonPlugins(theme),
      },
    });
  }

  function renderResiduals(canvasId, payload) {
    const points = payload?.points || [];
    if (points.length === 0) return null;

    const theme = getThemeTokens();
    const xVals = points.map((p) => p.x).filter((v) => typeof v === "number");
    let minX = Math.min(...xVals);
    let maxX = Math.max(...xVals);
    if (minX === maxX) {
      minX -= 1;
      maxX += 1;
    }

    return renderChart(canvasId, {
      type: "scatter",
      data: {
        datasets: [
          {
            label: "Residuals (Actual − Predicted)",
            data: points,
            backgroundColor: SERIES.amberSoft,
            pointRadius: 4,
          },
          {
            label: "Zero Error (y = 0)",
            type: "line",
            data: [
              { x: minX, y: 0 },
              { x: maxX, y: 0 },
            ],
            borderColor: theme.refLine,
            borderWidth: 1.5,
            borderDash: [6, 6],
            pointRadius: 0,
            fill: false,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: {
            type: "linear",
            ticks: { color: theme.textMuted },
            title: { display: true, text: "Predicted Value", color: theme.textSecondary },
            grid: { color: theme.grid },
          },
          y: {
            type: "linear",
            ticks: { color: theme.textMuted },
            title: { display: true, text: "Residual (y_true − y_pred)", color: theme.textSecondary },
            grid: { color: theme.grid },
          },
        },
        plugins: buildCommonPlugins(theme),
      },
    });
  }

  function renderResidualHistogram(canvasId, histogram) {
    if (!histogram || !Array.isArray(histogram.labels) || histogram.labels.length === 0) {
      return null;
    }
    const theme = getThemeTokens();
    return renderChart(canvasId, {
      type: "bar",
      data: {
        labels: histogram.labels,
        datasets: [
          {
            label: "Frequency",
            data: histogram.counts,
            backgroundColor: SERIES.tealSoft,
            borderRadius: 4,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          y: {
            beginAtZero: true,
            ticks: { precision: 0, color: theme.textMuted },
            title: { display: true, text: "Observation Count", color: theme.textSecondary },
            grid: { color: theme.grid },
          },
          x: {
            ticks: { color: theme.textMuted },
            title: { display: true, text: "Residual Bin Range", color: theme.textSecondary },
            grid: { display: false },
          },
        },
        plugins: buildCommonPlugins(theme, { legend: { display: false } }),
      },
    });
  }

  function renderAllModelsPrimary(canvasId, comparisonChart, taskType) {
    if (!comparisonChart || !Array.isArray(comparisonChart.labels) || comparisonChart.labels.length === 0) {
      return null;
    }
    const theme = getThemeTokens();
    const metricLabel = comparisonChart.primary_metric_name === "f1_weighted" ? "Weighted F1" : "R² Score";
    const scaleOptions =
      taskType === "classification"
        ? {
            min: 0,
            max: 1,
            ticks: { color: theme.textMuted },
            title: { display: true, text: metricLabel, color: theme.textSecondary },
            grid: { color: theme.grid },
          }
        : {
            ticks: { color: theme.textMuted },
            title: { display: true, text: metricLabel, color: theme.textSecondary },
            grid: { color: theme.grid },
          };

    return renderChart(canvasId, {
      type: "bar",
      data: {
        labels: comparisonChart.labels,
        datasets: [
          {
            label: metricLabel,
            data: comparisonChart.primary_scores,
            backgroundColor: comparisonChart.labels.map((_, idx) =>
              idx === 0 ? SERIES.tealSoft : SERIES.blueSoft
            ),
            borderRadius: 4,
          },
        ],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: scaleOptions,
          y: {
            ticks: { color: theme.textSecondary },
            grid: { display: false },
          },
        },
        plugins: buildCommonPlugins(theme, {
          legend: { display: false },
          tooltip: {
            callbacks: {
              afterLabel: (ctx) => {
                const dur = comparisonChart.train_durations_ms?.[ctx.dataIndex];
                return dur !== undefined ? `Train time: ${(dur / 1000).toFixed(3)}s (${dur} ms)` : "";
              },
            },
          },
        }),
      },
    });
  }

  function renderAllModelsDuration(canvasId, leaderboard) {
    const successful = (leaderboard || []).filter((e) => e.status === "success");
    if (successful.length === 0) {
      return null;
    }
    const theme = getThemeTokens();
    return renderChart(canvasId, {
      type: "bar",
      data: {
        labels: successful.map((e) => e.model_name),
        datasets: [
          {
            label: "Training Time (s)",
            data: successful.map((e) =>
              typeof e.training_time_sec === "number"
                ? e.training_time_sec
                : Number((e.train_duration_ms / 1000).toFixed(4))
            ),
            backgroundColor: SERIES.indigoSoft,
            borderRadius: 4,
          },
        ],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: {
            beginAtZero: true,
            ticks: { color: theme.textMuted },
            title: { display: true, text: "Duration (seconds)", color: theme.textSecondary },
            grid: { color: theme.grid },
          },
          y: {
            ticks: { color: theme.textSecondary },
            grid: { display: false },
          },
        },
        plugins: buildCommonPlugins(theme, {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (ctx) => `${ctx.parsed.x}s`,
            },
          },
        }),
      },
    });
  }

  function renderPredictionProbabilities(canvasId, probabilities) {
    if (!probabilities || Object.keys(probabilities).length === 0) {
      return null;
    }
    const theme = getThemeTokens();
    const entries = Object.entries(probabilities);
    return renderChart(canvasId, {
      type: "bar",
      data: {
        labels: entries.map(([label]) => truncateLabel(label, 20)),
        datasets: [
          {
            label: "Confidence (%)",
            data: entries.map(([, prob]) => Number((prob * 100).toFixed(2))),
            backgroundColor: entries.map((_, idx) =>
              idx === 0 ? SERIES.tealSoft : SERIES.blueSoft
            ),
            borderRadius: 4,
          },
        ],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: {
            min: 0,
            max: 100,
            ticks: { color: theme.textMuted },
            title: { display: true, text: "Class Probability (%)", color: theme.textSecondary },
            grid: { color: theme.grid },
          },
          y: {
            ticks: { color: theme.textSecondary },
            grid: { display: false },
          },
        },
        plugins: buildCommonPlugins(theme, {
          legend: { display: false },
          tooltip: {
            callbacks: {
              title: (items) => entries[items[0]?.dataIndex ?? 0]?.[0] ?? "",
              label: (ctx) => `${ctx.parsed.x}%`,
            },
          },
        }),
      },
    });
  }

  return {
    getThemeTokens,
    renderChart,
    destroyChart,
    destroyAllCharts,
    renderPerClassMetrics,
    renderRocCurve,
    renderFeatureImportance,
    renderActualVsPredicted,
    renderResiduals,
    renderResidualHistogram,
    renderAllModelsPrimary,
    renderAllModelsDuration,
    renderPredictionProbabilities,
  };
})();

window.ChartRegistry = ChartRegistry;
