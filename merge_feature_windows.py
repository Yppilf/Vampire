import pandas as pd
import numpy as np
import json

# ==========================
# CONFIG
# ==========================
input_csv = "so2_feature_windows.csv"
output_csv = "so2_merged_feature_windows.csv"

# ==========================
# LOAD DATA
# ==========================
df = pd.read_csv(input_csv)
df = df.sort_values(["background_file", "window_start"]).reset_index(drop=True)

merged_rows = []

# ==========================
# PROCESS PER BACKGROUND
# ==========================
for bg_file, group in df.groupby("background_file"):
    # Sort by start wavelength
    group = group.sort_values("window_start").reset_index(drop=True)

    # Initialize first merged window
    cur_start = group.loc[0, "window_start"]
    cur_end = group.loc[0, "window_end"]
    cur_features = [{
        "center": float(group.loc[0, "feature_center"]),
        "prominence": float(group.loc[0, "so2_prominence"]),
        "sign": int(group.loc[0, "so2_sign"])
    }]

    for i in range(1, len(group)):
        row = group.loc[i]
        w_start = row["window_start"]
        w_end = row["window_end"]
        feature = {
            "center": float(row["feature_center"]),
            "prominence": float(row["so2_prominence"]),
            "sign": int(row["so2_sign"])
        }

        if w_start <= cur_end:  # overlap → merge
            cur_end = max(cur_end, w_end)
            cur_features.append(feature)
        else:  # no overlap → save previous window
            merged_rows.append({
                "background_file": bg_file,
                "window_start": cur_start,
                "window_end": cur_end,
                "features": json.dumps(cur_features)
            })
            # start new window
            cur_start = w_start
            cur_end = w_end
            cur_features = [feature]

    # Save last window
    merged_rows.append({
        "background_file": bg_file,
        "window_start": cur_start,
        "window_end": cur_end,
        "features": json.dumps(cur_features)
    })

# ==========================
# SAVE MERGED CSV
# ==========================
df_merged = pd.DataFrame(merged_rows)
df_merged.to_csv(output_csv, index=False)
print(f"Saved merged windows CSV: {output_csv}")
print(df_merged.head())
