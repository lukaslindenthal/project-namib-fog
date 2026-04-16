# -------------------------------------------------------
# SCRIPT: 02_flc_analysis.py
# AUTHOR: Lukas Lindenthal
# DATE: December 2025
# PURPOSE:
#   - Load daily satellite low-cloud data
#   - Extract FLC values at Gobabeb for fog-event days
#   - Compute summary statistics by fog type
#   - Compute yearly summaries
#   - Save outputs and make simple plots
# -------------------------------------------------------

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xarray as xr

# -------------------------------------------------------
# Settings
# -------------------------------------------------------
FLC_PATH = Path("data/flc_daily_avg_Namib_combined_compressed.nc")
EVENTS_PATH = Path("data/data_derived/gobabeb_event_days_unique.csv")

OUT_DIR = Path("data/data_derived")
FIG_DIR = Path("figures")

OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

OUT_EVENTS_PATH = OUT_DIR / "gobabeb_event_days_unique_with_flc.csv"
OUT_SUMMARY_PATH = OUT_DIR / "flc_summary_by_fog_type_thr5_unique.csv"
OUT_YEARLY_PATH = OUT_DIR / "flc_yearly_by_fog_type_thr5_unique.csv"

THRESHOLD = 5.0
GOBA_LAT = -23.56
GOBA_LON = 15.04

# -------------------------------------------------------
# 1) Load data
# -------------------------------------------------------
ds_flc = xr.open_dataset(FLC_PATH)
events = pd.read_csv(EVENTS_PATH, parse_dates=["date"])

if "flc_avg" not in ds_flc:
    raise ValueError("Variable 'flc_avg' not found in the satellite dataset.")

# -------------------------------------------------------
# 2) Helper: extract nearest-grid time series at Gobabeb
# -------------------------------------------------------
def flc_timeseries_at_point(ds, var_name, lat, lon):
    da = ds[var_name]
    latc = ds["latitude"]
    lonc = ds["longitude"]

    # Case 1: 1D coordinates
    if latc.ndim == 1 and lonc.ndim == 1:
        return da.sel(latitude=lat, longitude=lon, method="nearest")

    # Case 2: 2D coordinates
    dist2 = (latc - lat) ** 2 + (lonc - lon) ** 2
    iy, ix = np.unravel_index(np.nanargmin(dist2.values), dist2.shape)
    ydim, xdim = dist2.dims
    return da.isel({ydim: iy, xdim: ix})

# -------------------------------------------------------
# 3) Filter event days to satellite coverage
# -------------------------------------------------------
sat_min = pd.to_datetime(ds_flc["time"].values).min()
sat_max = pd.to_datetime(ds_flc["time"].values).max()

events = events[(events["date"] >= sat_min) & (events["date"] <= sat_max)].copy()
events = events.sort_values("date").reset_index(drop=True)

print("Satellite coverage:", sat_min.date(), "to", sat_max.date())
print("Event days within coverage:", len(events))

# -------------------------------------------------------
# 4) Extract Gobabeb FLC values for event days
# -------------------------------------------------------
flc_goba_ts = flc_timeseries_at_point(ds_flc, "flc_avg", GOBA_LAT, GOBA_LON)

# Make sure the time coordinate is at daily precision
flc_goba_ts = flc_goba_ts.assign_coords(time=flc_goba_ts["time"].dt.floor("D"))

# Match satellite values to event dates
event_times = events["date"].dt.floor("D").to_numpy()
flc_on_event_days = flc_goba_ts.reindex(time=event_times)

# Add satellite values to event table
events["flc_gobabeb_pct"] = flc_on_event_days.to_series().values
events["flc_present"] = events["flc_gobabeb_pct"] >= THRESHOLD

# Keep only rows with valid satellite values for statistics
events_stats = events.dropna(subset=["flc_gobabeb_pct"]).copy()

# -------------------------------------------------------
# 5) Summary by fog type
# -------------------------------------------------------
summary = (
    events_stats.groupby("fog_type")
    .agg(
        n_days=("flc_present", "size"),
        n_flc_present=("flc_present", "sum"),
        fraction_flc_present=("flc_present", "mean"),
        mean_flc_pct=("flc_gobabeb_pct", "mean"),
        median_flc_pct=("flc_gobabeb_pct", "median"),
    )
    .reset_index()
)

summary["fraction_flc_present_pct"] = 100 * summary["fraction_flc_present"]

print("\nSummary by fog type:")
print(summary.sort_values("fog_type"))

# -------------------------------------------------------
# 6) Save main outputs
# -------------------------------------------------------
events.to_csv(OUT_EVENTS_PATH, index=False)
summary.to_csv(OUT_SUMMARY_PATH, index=False)

print("\nSaved:")
print(OUT_EVENTS_PATH)
print(OUT_SUMMARY_PATH)

# -------------------------------------------------------
# 7) Yearly summary
# -------------------------------------------------------
events_stats["year"] = events_stats["date"].dt.year

yearly = (
    events_stats.groupby(["year", "fog_type"])
    .agg(
        n_days=("flc_gobabeb_pct", "size"),
        mean_flc_pct=("flc_gobabeb_pct", "mean"),
        median_flc_pct=("flc_gobabeb_pct", "median"),
        fraction_flc_present=("flc_present", "mean"),
    )
    .reset_index()
)

yearly["fraction_flc_present_pct"] = 100 * yearly["fraction_flc_present"]

yearly.to_csv(OUT_YEARLY_PATH, index=False)

print("\nSaved:")
print(OUT_YEARLY_PATH)

# -------------------------------------------------------
# 8) Plot yearly mean FLC
# -------------------------------------------------------
pivot_mean = yearly.pivot(index="year", columns="fog_type", values="mean_flc_pct").sort_index()

fig, ax = plt.subplots(figsize=(8, 4.5))
pivot_mean.plot(marker="o", ax=ax)

ax.set_xlabel("Year")
ax.set_ylabel("Mean FLC occurrence at Gobabeb (%)")
ax.set_title("Interannual mean FLC on fog-event days")
ax.grid(True)

fig.tight_layout()
fig.savefig(FIG_DIR / "flc_timeseries_mean_by_fog_type.png", dpi=200, bbox_inches="tight")
plt.show()
plt.close(fig)

# -------------------------------------------------------
# 9) Plot yearly fraction of FLC-present days
# -------------------------------------------------------
pivot_frac = yearly.pivot(index="year", columns="fog_type", values="fraction_flc_present_pct").sort_index()

fig, ax = plt.subplots(figsize=(8, 4.5))
pivot_frac.plot(marker="o", ax=ax)

ax.set_xlabel("Year")
ax.set_ylabel(f"Fraction of days with FLC ≥ {THRESHOLD:.0f}% (%)")
ax.set_title("Interannual FLC-present fraction on fog-event days")
ax.grid(True)

fig.tight_layout()
fig.savefig(FIG_DIR / "flc_timeseries_fraction_present_by_fog_type.png", dpi=200, bbox_inches="tight")
plt.show()
plt.close(fig)

# -------------------------------------------------------
# 10) Print sample sizes by year and fog type
# -------------------------------------------------------
print("\nSample sizes by year and fog type:")
print(yearly.pivot_table(index="year", columns="fog_type", values="n_days", fill_value=0))