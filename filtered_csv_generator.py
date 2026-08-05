import pandas as pd

# ============================
# INPUT FILES
# ============================
manual_csv = "manual_filtered_windows.csv"        # slab_id,windows,comments
auto_csv   = "so2_merged_feature_windows.csv"  # background_file,window_start,window_end,features
output_csv = "filtered_good_windows.csv"

# ============================
# LOAD FILES
# ============================
df_manual = pd.read_csv(manual_csv)
df_auto = pd.read_csv(auto_csv)

# Convert "slab_XX.npz" → integer XX
df_auto["slab_id"] = df_auto["background_file"].str.extract(r"slab_(\d+)\.npz").astype(int)

# Convert manual "windows" column (e.g. "0,1,3") into lists of ints
def parse_window_list(s):
    if isinstance(s, str) and s.strip() != "":
        return [int(x.strip()) for x in s.split(",")]
    return []

df_manual["good_windows"] = df_manual["windows"].apply(parse_window_list)

# ============================
# FILTERING
# ============================
filtered_rows = []

for _, row in df_manual.iterrows():
    slab_id = row["slab_id"]
    good_windows = row["good_windows"]

    if not good_windows:
        continue  # skip slabs with no good windows

    # auto windows belonging to this slab_id
    df_slab = df_auto[df_auto["slab_id"] == slab_id].reset_index(drop=True)

    for widx in good_windows:
        if widx < len(df_slab):
            win = df_slab.loc[widx]
            filtered_rows.append({
                "background_file": win["background_file"],
                "window_start": win["window_start"],
                "window_end": win["window_end"],
            })
        else:
            print(f"WARNING: slab {slab_id} has no window index {widx} in auto CSV")

# ============================
# SAVE OUTPUT
# ============================
df_out = pd.DataFrame(filtered_rows)
df_out.to_csv(output_csv, index=False)

print(f"Saved filtered file with {len(df_out)} windows → {output_csv}")
