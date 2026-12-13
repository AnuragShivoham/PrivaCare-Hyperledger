
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

RESULTS_DIR = Path("results")

MATRIX_FILE = RESULTS_DIR / "confusion_matrix_average.csv"

OUTPUT_FILE = RESULTS_DIR / "confusion_matrix_visualization.png"

CLASS_LABELS = [
    "Healthy",
    "Pre-diabetic",
    "Hypertensive",
    "Metabolic Risk"
]


# --------------------------------------------------
# LOAD CONFUSION MATRIX
# --------------------------------------------------

if not MATRIX_FILE.exists():
    raise FileNotFoundError(
        f"Confusion matrix not found: {MATRIX_FILE}"
    )

df = pd.read_csv(MATRIX_FILE, index_col=0)

# Convert to numeric matrix
cm = df.to_numpy(dtype=float)

if cm.shape != (4, 4):
    raise ValueError(
        f"Expected a 4x4 confusion matrix, got {cm.shape}"
    )

# Ensure all values are valid
if not np.isfinite(cm).all() or (cm < 0).any():
    raise ValueError("Confusion matrix contains invalid values.")


# --------------------------------------------------
# ROW NORMALIZATION
# --------------------------------------------------

row_totals = cm.sum(axis=1, keepdims=True)

normalized_cm = np.divide(
    cm,
    row_totals,
    out=np.zeros_like(cm),
    where=row_totals != 0
) * 100


# --------------------------------------------------
# VISUALIZATION
# --------------------------------------------------

fig, axes = plt.subplots(
    1, 2,
    figsize=(15, 6)
)

fig.suptitle(
    "MediBELL Federated DP-GNB\n"
    "Confusion Matrix Analysis (ε = 0.5, 10 Trials)",
    fontsize=15,
    fontweight="bold"
)


# --------------------------------------------------
# HEATMAP 1: AVERAGE COUNTS
# --------------------------------------------------

im1 = axes[0].imshow(
    cm,
    interpolation="nearest",
    cmap="Blues"
)

axes[0].set_title("Average Confusion Matrix (Counts)")
axes[0].set_xlabel("Predicted Class")
axes[0].set_ylabel("Actual Class")

axes[0].set_xticks(range(4))
axes[0].set_yticks(range(4))

axes[0].set_xticklabels(CLASS_LABELS)
axes[0].set_yticklabels(CLASS_LABELS)

for i in range(4):
    for j in range(4):
        axes[0].text(
            j, i,
            f"{cm[i, j]:,.1f}",
            ha="center",
            va="center",
            color="black",
            fontsize=9
        )

fig.colorbar(
    im1,
    ax=axes[0],
    fraction=0.046,
    pad=0.04
)


# --------------------------------------------------
# HEATMAP 2: NORMALIZED PERCENTAGES
# --------------------------------------------------

im2 = axes[1].imshow(
    normalized_cm,
    interpolation="nearest",
    cmap="YlOrRd",
    vmin=0,
    vmax=100
)

axes[1].set_title("Normalized Confusion Matrix (%)")
axes[1].set_xlabel("Predicted Class")
axes[1].set_ylabel("Actual Class")

axes[1].set_xticks(range(4))
axes[1].set_yticks(range(4))

axes[1].set_xticklabels(CLASS_LABELS)
axes[1].set_yticklabels(CLASS_LABELS)

for i in range(4):
    for j in range(4):
        axes[1].text(
            j, i,
            f"{normalized_cm[i, j]:.2f}%",
            ha="center",
            va="center",
            color="black",
            fontsize=9
        )

fig.colorbar(
    im2,
    ax=axes[1],
    fraction=0.046,
    pad=0.04,
    label="Percentage (%)"
)


# --------------------------------------------------
# FINAL LAYOUT AND SAVE
# --------------------------------------------------

plt.tight_layout()

plt.savefig(
    OUTPUT_FILE,
    dpi=300,
    bbox_inches="tight"
)

print(f"\nVisualization saved: {OUTPUT_FILE}")

plt.show()
