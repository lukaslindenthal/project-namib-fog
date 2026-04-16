# -------------------------------------------------------
# SCRIPT: 05_lst_analysis.py
# AUTHOR: Lukas Lindenthal
# DATE: February 2026
# PURPOSE:
#   - Load Gobabeb LST NetCDF files
#   - Decode julian-date time information
#   - Extract LST values for the night window 22:00 to 07:00
#   - Join these values to isotope-classified fog event days
#   - Plot:
#       1) raw mean LST by fog type
#       2) mean LST change relative to 22:00 by fog type
#
# INPUTS:
#   - data/data_derived/gobabeb_event_days_unique_with_flc.csv
#   - data/GBB_W_data_2014-2020/*.nc
#
# OUTPUTS:
#   - data/data_derived/lst_night_by_fog_type.csv
#   - figures/lst_raw_2200_0700_by_fog_type.png
#   - figures/lst_change_relative_2200_by_fog_type.png
# -------------------------------------------------------

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xarray as xr

# -------------------------------------------------------
# Settings
# -------------------------------------------------------
EVENTS_PATH = Path("data/data_derived/gobabeb_event_days_unique_with_flc.csv")
LST_DIR = Path("data/GBB_W_data_2014-2020")
PATTERN = "*.nc"

OUT_TABLE = Path("data/data_derived/lst_night_by_fog_type.csv")
FIG_DIR = Path("figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

LST_VAR = "LST"
MAX_DIFF_MINUTES = 60

ORDER = ["Radiation fog", "Mixed fog", "Advection fog"]
COLORS = {
    "Radiation fog": "green",
    "Mixed fog": "orange",
    "Advection fog": "blue",
}

# Baseline and plotting hours
TARGET_HOURS = [22, 23, 0, 1, 2, 3, 4, 5, 6, 7]

# -------------------------------------------------------
# 1) Load event days
# -------------------------------------------------------
events = pd.read_csv(EVENTS_PATH, parse_dates=["date"])
events = events.sort_values("date").reset_index(drop=True)

print("Loaded event days:", len(events))

# -------------------------------------------------------
# 2) Find LST files
# -------------------------------------------------------
files = sorted(LST_DIR.glob(PATTERN))
if len(files) == 0:
    raise FileNotFoundError(f"No NetCDF files found in {LST_DIR}")

# -------------------------------------------------------
# 3) Load and combine LST data
# -------------------------------------------------------
all_parts = []

for f in files:
    ds = xr.open_dataset(f, decode_times=False)

    if "jul_date" not in ds:
        raise ValueError(f"'jul_date' not found in {f.name}")
    if LST_VAR not in ds:
        raise ValueError(f"'{LST_VAR}' not found in {f.name}")

    # Optional metadata check
    print(f"\nFile: {f.name}")
    print("LST attributes:", ds[LST_VAR].attrs)

    # Convert Julian date to datetime
    time = pd.to_datetime(ds["jul_date"].values - 2440587.5, unit="D", origin="unix")

    part = pd.DataFrame({
        "time": pd.to_datetime(time),
        "LST": pd.to_numeric(ds[LST_VAR].values, errors="coerce"),
    })

    part = part.dropna(subset=["LST"]).copy()
    all_parts.append(part)

lst = pd.concat(all_parts, ignore_index=True)
lst = lst.sort_values("time").reset_index(drop=True)

print("\nLoaded LST rows:", len(lst))
print("LST time range:", lst["time"].min(), "to", lst["time"].max())

# -------------------------------------------------------
# 4) Extract LST values for each event day
# -------------------------------------------------------
rows = []

for _, row in events.iterrows():
    date = pd.Timestamp(row["date"]).normalize()
    fog_type = row["fog_type"]

    out = {
        "date": date,
        "fog_type": fog_type,
    }

    for hour in TARGET_HOURS:
        # 22:00 and 23:00 belong to same evening
        # 00:00 to 07:00 belong to next calendar day
        if hour >= 22:
            target_time = date + pd.Timedelta(hours=hour)
        else:
            target_time = date + pd.Timedelta(days=1, hours=hour)

        col_name = f"lst_{hour:02d}00"

        diffs = (lst["time"] - target_time).abs()
        i = diffs.idxmin()

        nearest_time = lst.loc[i, "time"]
        nearest_lst = lst.loc[i, "LST"]
        diff_minutes = abs((nearest_time - target_time).total_seconds()) / 60.0

        if diff_minutes <= MAX_DIFF_MINUTES:
            out[col_name] = float(nearest_lst)
            out[f"dt_{hour:02d}00_min"] = float(diff_minutes)
        else:
            out[col_name] = np.nan
            out[f"dt_{hour:02d}00_min"] = np.nan

    rows.append(out)

df = pd.DataFrame(rows)

# Keep only rows with 22:00 baseline
df = df.dropna(subset=["lst_2200"]).copy()

# -------------------------------------------------------
# 5) Calculate LST change relative to 22:00
# -------------------------------------------------------
for hour in [23, 0, 1, 2, 3, 4, 5, 6, 7]:
    df[f"delta_{hour:02d}00"] = df[f"lst_{hour:02d}00"] - df["lst_2200"]

# By definition: change at 22:00 = 0
df["delta_2200"] = 0.0

# Save derived table
OUT_TABLE.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT_TABLE, index=False)

print("\nSaved:", OUT_TABLE)

# -------------------------------------------------------
# 6) Plot raw mean LST by fog type
# -------------------------------------------------------
x_labels = ["22", "23", "00", "01", "02", "03", "04", "05", "06", "07"]

fig, ax = plt.subplots(figsize=(8, 4.5))

for fog_type in ORDER:
    sub = df[df["fog_type"] == fog_type].copy()
    if len(sub) == 0:
        continue

    y = []
    for hour in TARGET_HOURS:
        y.append(sub[f"lst_{hour:02d}00"].mean())

    ax.plot(x_labels, y, marker="o", color=COLORS[fog_type], label=fog_type)

ax.set_title("Mean raw LST from 22:00 to 07:00 by fog type")
ax.set_xlabel("Time")
ax.set_ylabel("LST (K)")
ax.grid(True)
ax.legend()

fig.tight_layout()
fig.savefig(FIG_DIR / "lst_raw_2200_0700_by_fog_type.png", dpi=200, bbox_inches="tight")
plt.show()
plt.close(fig)

# -------------------------------------------------------
# 7) Plot mean LST change relative to 22:00
# -------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 4.5))

for fog_type in ORDER:
    sub = df[df["fog_type"] == fog_type].copy()
    if len(sub) == 0:
        continue

    y = []
    y.append(sub["delta_2200"].mean())

    for hour in [23, 0, 1, 2, 3, 4, 5, 6, 7]:
        y.append(sub[f"delta_{hour:02d}00"].mean())

    ax.plot(x_labels, y, marker="o", color=COLORS[fog_type], label=fog_type)

ax.axhline(0, color="black", linewidth=1)
ax.set_title("Mean LST change relative to 22:00 by fog type")
ax.set_xlabel("Time")
ax.set_ylabel("LST (K) change relative to 22:00")
ax.grid(True)
ax.legend()

fig.tight_layout()
fig.savefig(FIG_DIR / "lst_change_relative_2200_by_fog_type.png", dpi=200, bbox_inches="tight")
plt.show()
plt.close(fig)

# -------------------------------------------------------
# 8) Quick sample-size checks
# -------------------------------------------------------
print("\nNumber of event days used per fog type:")
print(df["fog_type"].value_counts())

print("\nNon-missing values per fog type and hour:")
for fog_type in ORDER:
    sub = df[df["fog_type"] == fog_type]
    print(f"\n{fog_type}")
    for hour in TARGET_HOURS:
        print(f"{hour:02d}:00 ->", sub[f"lst_{hour:02d}00"].notna().sum())