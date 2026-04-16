# -------------------------------------------------------
# SCRIPT: 02b_flc_analysis_maps.py
# AUTHOR: Lukas Lindenthal
# DATE: December 2025
# PURPOSE:
#   - Load daily satellite low-cloud data
#   - Plot selected event maps for a few radiation-fog case-study dates
#   - Save one map per date
# -------------------------------------------------------

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import xarray as xr

# -------------------------------------------------------
# Settings
# -------------------------------------------------------
FLC_PATH = Path("data/flc_daily_avg_Namib_combined_compressed.nc")
DATES_PATH = Path("data/data_derived/radiation_extreme_low_dates.csv")
FIG_DIR = Path("figures/flc_events")

FIG_DIR.mkdir(parents=True, exist_ok=True)

GOBA_LAT = -23.56
GOBA_LON = 15.04

# -------------------------------------------------------
# 1) Load data
# -------------------------------------------------------
ds_flc = xr.open_dataset(FLC_PATH)

if "flc_avg" not in ds_flc:
    raise ValueError("Variable 'flc_avg' not found in the satellite dataset.")

if not DATES_PATH.exists():
    raise FileNotFoundError(f"File not found: {DATES_PATH}")

flc = ds_flc["flc_avg"]

dates_df = pd.read_csv(DATES_PATH)
dates_df["Date/Time"] = pd.to_datetime(dates_df["Date/Time"], errors="coerce")
dates_df = dates_df.dropna(subset=["Date/Time"]).copy()

date_list = dates_df["Date/Time"].dt.strftime("%Y-%m-%d").tolist()

sat_min = str(ds_flc["time"].values[0])[:10]
sat_max = str(ds_flc["time"].values[-1])[:10]

print("Satellite coverage:", sat_min, "to", sat_max)
print("Dates to plot:", date_list)

# -------------------------------------------------------
# 2) Plot and save one map per date
# -------------------------------------------------------
for date_str in date_list:
    if date_str < sat_min or date_str > sat_max:
        print(f"Skipping {date_str} (outside satellite coverage)")
        continue

    day = flc.sel(time=date_str)

    fig, ax = plt.subplots(figsize=(8, 5))

    mesh = ax.pcolormesh(
        ds_flc["longitude"],
        ds_flc["latitude"],
        day,
        shading="auto",
        vmin=0,
        vmax=100
    )

    ax.scatter(GOBA_LON, GOBA_LAT, color="red", s=80, marker=".", label="Gobabeb")

    ax.set_title(f"FLC daily average (%) - {date_str}")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend()

    plt.colorbar(mesh, ax=ax, label="FLC occurrence (%)")

    fig.savefig(FIG_DIR / f"flc_{date_str}.png", dpi=200, bbox_inches="tight")
    plt.show()
    plt.close(fig)

    print(f"Saved: {FIG_DIR / f'flc_{date_str}.png'}")