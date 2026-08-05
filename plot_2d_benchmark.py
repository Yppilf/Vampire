import re
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ============================================================
# CONFIG
# ============================================================

CSV_FILE = "2d_thermochemical_v2/all_conclusions_simple.csv"
OUTPUT_DIR = "2d_thermochemical_v2/benchmark_plots_simple_reworked"
UPPER_TRESHOLD = 0.20
LOWER_TRESHOLD = 0.12

Path(OUTPUT_DIR).mkdir(exist_ok=True)

# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(CSV_FILE)

# ============================================================
# PARSE FILENAMES
# ============================================================

def parse_abundance(value_str):
    """
    Robust parsing that always returns clean Python floats.
    """

    value_str = str(value_str)

    # 02 -> 0.2, 01 -> 0.1
    if re.fullmatch(r"0\d+", value_str):
        return float("0." + value_str[1:])

    return float(value_str)


def extract_parameters(filename):

    clean = filename.replace("_ccout.csv", "").replace(".csv", "")

    has_so2 = "_noSO2" not in clean

    pattern = r'(\d+)S(\d+)C(\d+)'

    match = re.search(pattern, clean)

    if match is None:
        raise ValueError(f"Could not parse filename: {filename}")

    s_val = parse_abundance(match.group(1))
    c_val = parse_abundance(match.group(2))
    o_val = parse_abundance(match.group(3))

    return pd.Series({
        "S_abundance": s_val,
        "C_abundance": c_val,
        "O_abundance": o_val,
        "SO2_included": has_so2
    })


# Apply parsing
df = pd.concat(
    [df, df["input_file"].apply(extract_parameters)],
    axis=1
)

for col in ["S_abundance", "C_abundance", "O_abundance"]:
    df[col] = df[col].astype(float).round(10)

# ============================================================
# COMPUTE C/O RATIO
# ============================================================

df["C/O_ratio"] = (
    df["C_abundance"] / df["O_abundance"]
).astype(float)

df["C/O_ratio"] = df["C/O_ratio"].round(6)

# ============================================================
# CREATE REGIME LABELS PER SPECIES
# ============================================================

def create_regime_mapping(values):
    unique_sorted = sorted(set(float(v) for v in values))

    mapping = {}

    if len(unique_sorted) == 1:
        mapping[unique_sorted[0]] = "Enhanced"
        return mapping

    mapping[unique_sorted[0]] = "Depleted"
    mapping[unique_sorted[-1]] = "Solar"

    if len(unique_sorted) == 3:
        mapping[unique_sorted[1]] = "Enhanced"

    return mapping


REGIME_MAPS = {
    "S_abundance": create_regime_mapping(df["S_abundance"]),
    "C_abundance": create_regime_mapping(df["C_abundance"]),
    "O_abundance": create_regime_mapping(df["O_abundance"]),
}

# ============================================================
# PLOTTING
# ============================================================

def make_plot(parameter):

    plt.figure(figsize=(11, 7))

    # --------------------------------------------------------
    # Evenly spaced x positions
    # --------------------------------------------------------

    unique_vals = sorted(df[parameter].unique())

    x_positions = {
        val: i
        for i, val in enumerate(unique_vals)
    }

    # Regime labels
    regime_map = REGIME_MAPS[parameter]

    # --------------------------------------------------------
    # Plot points
    # --------------------------------------------------------
    for idx, row in df.iterrows():

        x = x_positions[row[parameter]]
        y = row["ensemble_confidence"]

        jitter = 0.10 * ((idx % 5) - 2)

        marker = "o" if row["SO2_included"] else "x"
        color = "cyan" if row["SO2_included"] else "r"

        plt.scatter(
            x + jitter,
            y,
            color=color,
            s=100,
            alpha=0.8,
            marker=marker
        )

        # ----------------------------------------------------
        # Annotation
        # ----------------------------------------------------

        def fmt_abundance(value):
            value = float(value)

            if value.is_integer():
                return str(int(value))

            return str(value)
        
        pieces = []

        if parameter != "S_abundance":
            pieces.append(f"{fmt_abundance(row['S_abundance'])}S")

        if parameter != "C_abundance":
            pieces.append(f"{fmt_abundance(row['C_abundance'])}C")

        if parameter != "O_abundance":
            pieces.append(f"{fmt_abundance(row['O_abundance'])}O")

        annotation =  "".join(pieces)

        plt.annotate(
            annotation,
            (x + jitter, y),
            textcoords="offset points",
            xytext=(8, 8),
            fontsize=10,
            alpha=0.8,
            rotation=45,
            ha="left",
            va="bottom"
        )

    # --------------------------------------------------------
    # Threshold lines
    # --------------------------------------------------------

    plt.axhline(
        UPPER_TRESHOLD,
        linestyle="--",
        alpha=0.7,
        label=f"Detection threshold ({UPPER_TRESHOLD})"
    )

    plt.axhline(
        LOWER_TRESHOLD,
        linestyle=":",
        alpha=0.7,
        label=f"Tentative threshold ({LOWER_TRESHOLD})"
    )

    # --------------------------------------------------------
    # X-axis labels
    # --------------------------------------------------------

    tick_labels = [
        f"{regime_map.get(float(v), "Unknown")}\n({v})"
        for v in unique_vals
    ]

    plt.xticks(
        list(x_positions.values()),
        tick_labels,
        fontsize=15
    )

    plt.yticks(fontsize=15)

    # --------------------------------------------------------
    # Legend
    # --------------------------------------------------------

    plt.scatter([], [], marker="o", c="cyan", label="SO2 included")
    plt.scatter([], [], marker="x", c="r", label="No SO2")

    # --------------------------------------------------------
    # Styling
    # --------------------------------------------------------

    plt.xlabel(parameter.replace("_", " "), fontsize=18)
    plt.ylabel("Ensemble confidence", fontsize=18)

    # plt.title(f"{parameter} vs model confidence")

    plt.grid(True, alpha=0.3)

    plt.legend(fontsize=18)

    # Extend for annotation margin
    ax = plt.gca()

    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()

    ax.set_xlim(xmin - 0.5, xmax + 0.5)
    ax.set_ylim(ymin - 0.05, ymax + 0.05)

    plt.tight_layout()

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    output_path = Path(OUTPUT_DIR) / f"{parameter}_confidence.png"

    plt.savefig(output_path, dpi=300)

    print(f"Saved: {output_path}")

    plt.close()


# ============================================================
# GENERATE ALL PLOTS
# ============================================================

for param in [
    "S_abundance",
    "C_abundance",
    "O_abundance"
]:
    make_plot(param)

# # Generate C/O plot:
# plt.figure(figsize=(11, 7))

# # --------------------------------------------------------
# # Evenly spaced x positions
# # --------------------------------------------------------

# unique_vals = sorted(df["C/O_ratio"].unique())

# x_positions = {
#     val: i
#     for i, val in enumerate(unique_vals)
# }


# # --------------------------------------------------------
# # Plot points
# # --------------------------------------------------------

# for idx, row in df.iterrows():

#     x = x_positions[row["C/O_ratio"]]
#     y = row["ensemble_confidence"]

#     # Small jitter so overlapping points become visible
#     jitter = 0.05 * ((idx % 5) - 2)

#     marker = "o" if row["SO2_included"] else "x"
#     color = "cyan" if row["SO2_included"] else "r"

#     plt.scatter(
#         x + jitter,
#         y,
#         color=color,
#         s=100,
#         alpha=0.8,
#         marker=marker
#     )

#     # ----------------------------------------------------
#     # Annotation
#     # ----------------------------------------------------

#     # annotation = (
#     #     f"S={row['S_abundance']}, "
#     #     f"C={row['C_abundance']}, "
#     #     f"O={row['O_abundance']}"
#     # )

#     # plt.annotate(
#     #     annotation,
#     #     (x + jitter, y),
#     #     textcoords="offset points",
#     #     xytext=(5, 5),
#     #     fontsize=7,
#     #     alpha=0.8
#     # )

# # --------------------------------------------------------
# # Threshold lines
# # --------------------------------------------------------

# plt.axhline(
#     UPPER_TRESHOLD,
#     linestyle="--",
#     alpha=0.7,
#     label=f"Detection threshold ({UPPER_TRESHOLD})"
# )

# plt.axhline(
#     LOWER_TRESHOLD,
#     linestyle=":",
#     alpha=0.7,
#     label=f"Tentative threshold ({LOWER_TRESHOLD})"
# )

# # --------------------------------------------------------
# # X-axis labels
# # --------------------------------------------------------

# # tick_labels = [
# #     f"{regime_map.get(float(v), "Unknown")}\n({v})"
# #     for v in unique_vals
# # ]

# # plt.xticks(
# #     list(x_positions.values()),
# #     tick_labels
# # )

# # --------------------------------------------------------
# # Legend
# # --------------------------------------------------------

# plt.scatter([], [], marker="o", c="cyan", label="SO2 included")
# plt.scatter([], [], marker="x", c="r", label="No SO2")

# # --------------------------------------------------------
# # Styling
# # --------------------------------------------------------

# plt.xlabel("C/O ratio")
# plt.ylabel("Ensemble confidence")

# plt.title(f"C/O ratio vs model confidence")

# plt.grid(True, alpha=0.3)

# plt.legend()

# plt.tight_layout()

# # --------------------------------------------------------
# # Save
# # --------------------------------------------------------

# output_path = Path(OUTPUT_DIR) / f"CO_ratio_confidence.png"

# plt.savefig(output_path, dpi=300)

# print(f"Saved: {output_path}")

# plt.close()

# print("\nDone.")