import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score

# =========================
# SETTINGS
# =========================

csv_file = "blind_overplots_multicomponent/blind_master_results_multicomponent.csv"
output_dir = "blind_analysis_outputs_multicomponent"
os.makedirs(output_dir, exist_ok=True)

# =========================
# LOAD DATA
# =========================
df = pd.read_csv(csv_file)

# =========================
# 1) CONFUSION MATRICES
# =========================
def add_jitter(x, y, x_scale=0.02, y_scale=5):
    """
    Add small random offsets to avoid overlapping points.
    
    x_scale: jitter in log10(CD)
    y_scale: jitter in temperature units
    """
    x_j = x + np.random.normal(0, x_scale, size=len(x))
    y_j = y + np.random.normal(0, y_scale, size=len(y))
    return x_j, y_j

def make_confusion(true, pred, title, filename):
    cm = confusion_matrix(true, pred)
    acc = accuracy_score(true, pred)

    plt.figure()
    plt.imshow(cm)
    plt.title(f"{title}\nAccuracy = {acc:.3f}")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks([0, 1])
    plt.yticks([0, 1])

    for i in range(2):
        for j in range(2):
            plt.text(j, i, cm[i, j], ha="center", va="center")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, filename))
    plt.close()

make_confusion(
    df["true_binary"],
    df["model_binary"],
    "Model Confusion Matrix",
    "confusion_matrix_model.png"
)

make_confusion(
    df["true_binary"],
    df["human_binary"],
    "Human Confusion Matrix",
    "confusion_matrix_human.png"
)

# =========================
# 2) PARAMETER SPACE SCATTER WITH BOUNDARY
# =========================

df_pos = df[df["true_binary"] == 1].copy()

plt.figure(figsize=(7,6))

style_map = {
    (0, 0): {"color": "blue",  "marker": "o"},
    (0, 1): {"color": "green", "marker": "s"},
    (1, 0): {"color": "orange","marker": "v"},
    (1, 1): {"color": "red",   "marker": "H"},
}

for human_val in [0, 1]:
    for model_val in [0, 1]:

        subset = df_pos[
            (df_pos["human_binary"] == human_val) &
            (df_pos["model_binary"] == model_val)
        ]

        if len(subset) == 0:
            continue

        x = np.log10(subset["so2_cd"])
        y = subset["so2_temp"]

        xj, yj = add_jitter(x, y)

        style = style_map[(human_val, model_val)]

        plt.scatter(
            xj,
            yj,
            color=style["color"],
            marker=style["marker"],
            label=f"Human={human_val}, Model={model_val}",
            alpha=0.7,
            edgecolor="k",
            linewidth=0.3
        )

# =========================
# Overlay quadratic boundary
# =========================

T_grid = np.linspace(df_pos["so2_temp"].min(),
                     df_pos["so2_temp"].max(),
                     300)

logT = np.log10(T_grid)

logCD_boundary = (
    3.4738 * logT**2
    - 20.3635 * logT
    + 45.2934
)

plt.plot(
    logCD_boundary,
    T_grid,
    linestyle="--",
    linewidth=2,
    label="Detectability Boundary"
)

plt.xlabel("log10(SO2 Column Density)")
plt.ylabel("SO2 Temperature")
plt.title("Detection Results in Parameter Space")

plt.gca().invert_yaxis()

plt.legend(
    bbox_to_anchor=(1.02, 1),
    loc="upper left",
    borderaxespad=0.
)

plt.tight_layout()
plt.savefig(
    os.path.join(output_dir, "parameter_space_with_boundary.png"),
    bbox_inches="tight"
)
plt.close()

# =========================
# 3) CONFIDENCE VS CORRECTNESS
# =========================

df["model_correct"] = (df["true_binary"] == df["model_binary"]).astype(int)

plt.figure()
plt.scatter(df["ensemble_confidence"], df["model_correct"])
plt.xlabel("Model Confidence")
plt.ylabel("Correct (1=True, 0=False)")
plt.title("Model Confidence vs Correctness")

plt.tight_layout()
plt.savefig(os.path.join(output_dir, "confidence_vs_correctness.png"))
plt.close()

# =========================
# 4) PARAMETER SPACE — MODEL CONFIDENCE
# =========================

df_pos = df[df["true_binary"] == 1].copy()

plt.figure(figsize=(7,6))

x = np.log10(df_pos["so2_cd"])
y = df_pos["so2_temp"]

xj, yj = add_jitter(x, y)

sc = plt.scatter(
    xj,
    yj,
    c=df_pos["ensemble_confidence"],
)
cbar = plt.colorbar(sc)
cbar.set_label("Model Confidence")

# Overlay boundary again
T_grid = np.linspace(df_pos["so2_temp"].min(),
                     df_pos["so2_temp"].max(),
                     300)

logT = np.log10(T_grid)

logCD_boundary = (
    3.9254 * logT**2
    - 22.5510 * logT
    + 47.5554
)

plt.plot(
    logCD_boundary,
    T_grid,
    linestyle="--",
    linewidth=2,
    label="Detectability Boundary"
)

plt.xlabel("log10(SO2 Column Density)")
plt.ylabel("SO2 Temperature")
plt.title("Model Confidence Across Parameter Space")

plt.gca().invert_yaxis()

plt.tight_layout()
plt.savefig(
    os.path.join(output_dir, "parameter_space_model_confidence.png"),
    bbox_inches="tight"
)
plt.close()

print(f"\nAnalysis complete.")
print(f"Outputs saved in: {output_dir}")

