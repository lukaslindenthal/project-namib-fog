# -------------------------------------------------------
# SCRIPT: 01_isotope_classification.py
# AUTHOR: Lukas Lindenthal
# DATE: November 2025
# PURPOSE:
#   - Load isotope dataset
#   - Classify fog type using Li et al. threshold method
#   - Filter Gobabeb fog samples
#   - Save sample-level and day-level outputs
#   - Export a few radiation-fog dates for later map plots
# -------------------------------------------------------

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# -------------------------------------------------------
# Settings
# -------------------------------------------------------
FILE_PATH = "data/Gobabeb_decade-long_isotopes_2H_18O.tab"
OUT_DIR = Path("data/data_derived")
FIG_DIR = Path("figures")

OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

FOG_PRIORITY = {
    "Radiation fog": 0,
    "Mixed fog": 1,
    "Advection fog": 2
}

LMWL_SLOPE = 5.8
LMWL_INTERCEPT = -5.2

# -------------------------------------------------------
# 1) Load data
# -------------------------------------------------------
df = pd.read_csv(FILE_PATH, sep="\t", skiprows=41)

needed_cols = ["Event", "Samp type", "Date/Time", "δ18O [‰]", "δD [‰ SMOW]"]
for col in needed_cols:
    if col not in df.columns:
        raise ValueError(f"Missing expected column: {col}")

# -------------------------------------------------------
# 2) Classify fog type
# -------------------------------------------------------
def classify_fog(row):
    x = row["δ18O [‰]"]
    y = row["δD [‰ SMOW]"]

    if pd.isna(x) or pd.isna(y):
        return np.nan

    d_excess = y - 8.0 * x
    lc_excess = y - (LMWL_SLOPE * x + LMWL_INTERCEPT)  # = y - (5.8*x - 5.2)

    if lc_excess < 0.5:
        return "Radiation fog"
    elif (d_excess < 7.0) and (lc_excess > 0.5):
        return "Mixed fog"
    else:
        return "Advection fog"

df["fog_type"] = df.apply(classify_fog, axis=1)
df["d_excess"] = df["δD [‰ SMOW]"] - 8.0 * df["δ18O [‰]"]
df["lc_excess"] = df["δD [‰ SMOW]"] - (LMWL_SLOPE * df["δ18O [‰]"] + LMWL_INTERCEPT)

# -------------------------------------------------------
# 3) Filter Gobabeb fog samples
# -------------------------------------------------------
df_goba = df[df["Event"] == "Gobabeb"].copy()
df_goba = df_goba[df_goba["Samp type"].str.contains("fog", case=False, na=False)].copy()

df_goba["Date/Time"] = pd.to_datetime(df_goba["Date/Time"], errors="coerce")
df_goba = df_goba.dropna(subset=["Date/Time"]).copy()
df_goba["date"] = df_goba["Date/Time"].dt.floor("D")

print("Gobabeb fog samples:", len(df_goba))

# -------------------------------------------------------
# 4) Plot isotope classification
# -------------------------------------------------------
colors = {
    "Radiation fog": "green",
    "Mixed fog": "orange",
    "Advection fog": "blue"
}

x_vals = np.linspace(df_goba["δ18O [‰]"].min() - 1, df_goba["δ18O [‰]"].max() + 1, 200)

fig, ax = plt.subplots(figsize=(7, 5))

for fog_type, group in df_goba.groupby("fog_type"):
    ax.scatter(
        group["δ18O [‰]"],
        group["δD [‰ SMOW]"],
        color=colors.get(fog_type, "black"),
        label=fog_type,
        alpha=0.7
    )

# Fitted fog water lines for visual reference
ax.plot(x_vals, 5.2 * x_vals - 8.6, color="green", linestyle="--", linewidth=1)
ax.plot(x_vals, 5.8 * x_vals + 0.4, color="orange", linestyle="--", linewidth=1)
ax.plot(x_vals, 6.3 * x_vals + 8.2, color="blue", linestyle="--", linewidth=1)

# GMWL and LMWL
ax.plot(x_vals, 8 * x_vals + 10, color="black", linewidth=1, label="GMWL")
ax.plot(x_vals, 5.8 * x_vals - 5.2, color="grey", linewidth=1, label="LMWL")

ax.set_xlim(-8, 12)
ax.set_ylim(-50, 75)
ax.set_xlabel("δ¹⁸O (‰)")
ax.set_ylabel("δ²H (‰)")
ax.grid(True)
ax.legend()

fig.savefig(FIG_DIR / "fog_isotopes_gobabeb.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close(fig)

# -------------------------------------------------------
# 5) Select a few radiation-fog samples closest to the fitted line
# -------------------------------------------------------
def distance_to_line(row):
    x = row["δ18O [‰]"]
    y = row["δD [‰ SMOW]"]

    if row["fog_type"] == "Radiation fog":
        y_line = 5.2 * x - 8.6
    elif row["fog_type"] == "Mixed fog":
        y_line = 5.8 * x + 0.4
    else:
        y_line = 6.3 * x + 8.2

    return abs(y - y_line)

df_goba["distance_from_regression"] = df_goba.apply(distance_to_line, axis=1)

radiation_bestfit = (
    df_goba[df_goba["fog_type"] == "Radiation fog"]
    .nsmallest(5, "distance_from_regression")
    .copy()
)

print("\nRadiation-fog samples closest to the fitted radiation line:")
print(radiation_bestfit[["Date/Time", "distance_from_regression"]])

radiation_bestfit[["Date/Time"]].to_csv(
    OUT_DIR / "radiation_extreme_low_dates.csv",
    index=False
)

# -------------------------------------------------------
# 6) Build one fog type per day
# -------------------------------------------------------
counts = (
    df_goba.groupby(["date", "fog_type"])
    .size()
    .reset_index(name="n_samples")
)

counts["priority"] = counts["fog_type"].map(FOG_PRIORITY)

events_day = (
    counts.sort_values(["date", "n_samples", "priority"], ascending=[True, False, True])
    .drop_duplicates("date")
    [["date", "fog_type", "n_samples"]]
    .rename(columns={"n_samples": "n_samples_day"})
    .reset_index(drop=True)
)

print("\nDaily event table rows:", len(events_day))
print("Unique dates:", events_day["date"].nunique())

# -------------------------------------------------------
# 7) Save outputs
# -------------------------------------------------------
df_goba.to_parquet(OUT_DIR / "gobabeb_fog_samples.parquet", index=False)
events_day.to_csv(OUT_DIR / "gobabeb_event_days_unique.csv", index=False)

print("\nSaved:")
print(OUT_DIR / "gobabeb_fog_samples.parquet")
print(OUT_DIR / "gobabeb_event_days_unique.csv")
print(OUT_DIR / "radiation_extreme_low_dates.csv")