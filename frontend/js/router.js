/**
 * Hash-based workspace router for the 6-workspace ML Dashboard shell.
 * Ensures only the active workspace is visible and invalid hashes fall back to #overview.
 */
const WorkspaceRouter = (() => {
  const WORKSPACES = {
    overview: {
      title: "Overview",
      subtitle: "Session status, guided workflow, and recent activity",
    },
    dataset: {
      title: "Dataset",
      subtitle: "Upload CSV/Excel data, configure target & task, and inspect columns",
    },
    train: {
      title: "Configure & Train",
      subtitle: "Select Single Model or All Models sequential training",
    },
    results: {
      title: "Model Results",
      subtitle: "Detailed evaluation metrics and diagnostic visualizations",
    },
    comparison: {
      title: "Model Comparison",
      subtitle: "Ranked sequential leaderboard and cross-model comparison",
    },
    predictions: {
      title: "Predictions",
      subtitle: "Custom single-row inference against the active trained pipeline",
    },
  };

  function closeMobileDrawer() {
    const sidebar = document.getElementById("app-sidebar");
    const backdrop = document.getElementById("sidebar-backdrop");
    sidebar?.classList.remove("is-open");
    if (backdrop) backdrop.hidden = true;
  }

  function openMobileDrawer() {
    const sidebar = document.getElementById("app-sidebar");
    const backdrop = document.getElementById("sidebar-backdrop");
    sidebar?.classList.add("is-open");
    if (backdrop) backdrop.hidden = false;
  }

  function resolveWorkspace(rawHash) {
    const cleaned = String(rawHash || "")
      .replace(/^#\/?/, "")
      .trim()
      .toLowerCase();
    return Object.prototype.hasOwnProperty.call(WORKSPACES, cleaned)
      ? cleaned
      : "overview";
  }

  function navigate(workspaceKey, updateHash = true) {
    const resolved = resolveWorkspace(workspaceKey);
    const meta = WORKSPACES[resolved];

    // Toggle workspace section visibility strictly via hidden attribute
    const views = document.querySelectorAll(".workspace-view[data-workspace]");
    views.forEach((section) => {
      section.hidden = section.getAttribute("data-workspace") !== resolved;
    });

    // Update sidebar active state
    const navItems = document.querySelectorAll(".nav-item[data-nav]");
    navItems.forEach((btn) => {
      const isActive = btn.getAttribute("data-nav") === resolved;
      btn.classList.toggle("is-active", isActive);
      btn.setAttribute("aria-current", isActive ? "page" : "false");
    });

    // Update topbar title & subtitle
    const titleEl = document.getElementById("topbar-workspace-title");
    const subtitleEl = document.getElementById("topbar-workspace-subtitle");
    if (titleEl) titleEl.textContent = meta.title;
    if (subtitleEl) subtitleEl.textContent = meta.subtitle;

    if (updateHash && window.location.hash !== `#${resolved}`) {
      window.location.hash = `#${resolved}`;
    }

    closeMobileDrawer();
    window.StateStore.setActiveWorkspace(resolved);
  }

  function init() {
    // Sidebar nav items
    document.querySelectorAll("[data-nav]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.getAttribute("data-nav");
        if (target) navigate(target, true);
      });
    });

    // Brand link & inline quick-action buttons
    document.querySelectorAll("[data-nav-target], [data-go]").forEach((el) => {
      el.addEventListener("click", (event) => {
        const target = el.getAttribute("data-nav-target") || el.getAttribute("data-go");
        if (target) {
          event.preventDefault();
          navigate(target, true);
        }
      });
    });

    // Mobile drawer controls
    document.getElementById("mobile-menu-btn")?.addEventListener("click", openMobileDrawer);
    document.getElementById("sidebar-close-btn")?.addEventListener("click", closeMobileDrawer);
    document.getElementById("sidebar-backdrop")?.addEventListener("click", closeMobileDrawer);

    window.addEventListener("hashchange", () => {
      navigate(window.location.hash, false);
    });

    const initial = resolveWorkspace(window.location.hash);
    navigate(initial, Boolean(window.location.hash));
  }

  return {
    init,
    navigate,
    resolveWorkspace,
  };
})();

window.WorkspaceRouter = WorkspaceRouter;
