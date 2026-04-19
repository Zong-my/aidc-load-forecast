"""Global configuration: path constants, plotting defaults."""

import os

# ── Path constants (relative to project root) ──────────────────
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

# ── Plotting defaults ──────────────────────────────────────────
FIGURE_DPI = 1200
FIGURE_FORMAT = "svg"
FIGURE_FORMATS = ("svg", "png")
PNG_DPI = 300

# Color palette (colorblind-friendly)
COLORS = {
    "primary":    "#1f77b4",
    "secondary":  "#ff7f0e",
    "tertiary":   "#2ca02c",
    "quaternary": "#d62728",
    "gray":       "#7f7f7f",
    "light_gray": "#c7c7c7",
}

PHASE_COLORS = {
    "init":       "#e0e0e0",
    "early":      "#cce5ff",
    "late":       "#fff3cd",
    "shutdown":   "#f8d7da",
}
