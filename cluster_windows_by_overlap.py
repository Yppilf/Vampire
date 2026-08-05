import pandas as pd
import ast

df = pd.read_csv("window_molecule_dependency_summary.csv")

# Sort windows by start position
df_sorted = df.sort_values("window_start").reset_index(drop=True)

merged = []
current_start = df_sorted.loc[0, "window_start"]
current_end   = df_sorted.loc[0, "window_end"]
current_indices = [0]

def overlaps(a_start, a_end, b_start, b_end, tol=0.01):
    return not (a_end < b_start - tol or b_end < a_start - tol)

for i in range(1, len(df_sorted)):
    ws = df_sorted.loc[i, "window_start"]
    we = df_sorted.loc[i, "window_end"]

    # Direct overlap ONLY — no cascade-expansion
    if overlaps(current_start, current_end, ws, we):
        # merge
        current_start = min(current_start, ws)
        current_end   = max(current_end, we)
        current_indices.append(i)
    else:
        # finalize group
        merged.append((current_start, current_end, current_indices))
        # start new group
        current_start = ws
        current_end   = we
        current_indices = [i]

# Append last group
merged.append((current_start, current_end, current_indices))

# ------------------------------------------------------------
# Aggregate groups
# ------------------------------------------------------------
records = []

for w_start, w_end, idx_list in merged:
    sub = df_sorted.loc[idx_list]
    slabs_present = sorted(sub["background_file"].unique().tolist())
    species_present = sorted(sub["molecule"].unique().tolist())
    species_stats = {}

    for mol in species_present:
        sub_m = sub[sub["molecule"] == mol]
        species_stats[mol] = {
            "min_temp": float(sub_m["temperature"].min()),
            "max_temp": float(sub_m["temperature"].max()),
            "min_density": float(sub_m["density"].min()),
            "max_density": float(sub_m["density"].max())
        }

    records.append({
        "window_start": float(w_start),
        "window_end": float(w_end),
        "window_center": 0.5 * (w_start + w_end),
        "num_slabs": len(slabs_present),
        "slabs_present": slabs_present,
        "species_present": species_present,
        "species_stats": species_stats
    })

out = pd.DataFrame(records)
out.to_csv("window_clusters.csv", index=False)
print("Saved window_clusters.csv")
