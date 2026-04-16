# -------------------------------------------------------
# SCRIPT: 04_flc_composites.py
# AUTHOR: Lukas Lindenthal
# DATE: February 2026
# PURPOSE:
#   - Create mean spatial composites of daily low-cloud occurrence (FLC)
#     for isotope-classified fog-event days at Gobabeb
#   - Create one difference map: Radiation fog minus Advection fog
# -------------------------------------------------------

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import xarray as xr
from scipy.stats import ttest_ind

# -------------------------------------------------------
# Settings
# -------------------------------------------------------
FLC_PATH = Path("data/flc_daily_avg_Namib_combined_compressed.nc")
EVENTS_PATH = Path("data/data_derived/gobabeb_event_days_unique_with_flc.csv")

FIG_DIR = Path("figures/flc_composites")
FIG_DIR.mkdir(parents=True, exist_ok=True)

GOBA_LAT = -23.56
GOBA_LON = 15.04

CM_LAT = -23.05
CM_LON = 14.62

FOG_ORDER = ["Radiation fog", "Mixed fog", "Advection fog"]

# Optional crop extent for plotting: (lon_min, lon_max, lat_min, lat_max)
CROP_EXTENT = (14.0, 16.0, -24.0, -22.0)

# Plot settings
MEAN_VMAX = 40.0
DIFF_VMAX = 20.0

# -------------------------------------------------------
# 1) Load data
# -------------------------------------------------------
ds = xr.open_dataset(FLC_PATH)

# if "flc_avg" not in ds:
#     raise ValueError("Variable 'flc_avg' not found in satellite dataset.")
# if "latitude" not in ds or "longitude" not in ds:
#     raise ValueError("Coordinates 'latitude' and 'longitude' not found in satellite dataset.")

flc = ds["flc_avg"]
lat = ds["latitude"]
lon = ds["longitude"]

events = pd.read_csv(EVENTS_PATH, parse_dates=["date"]).sort_values("date").reset_index(drop=True)

# Keep only event days within satellite time coverage
sat_min = pd.to_datetime(ds["time"].values).min()
sat_max = pd.to_datetime(ds["time"].values).max()

events = events[(events["date"] >= sat_min) & (events["date"] <= sat_max)].copy()
events["date_str"] = events["date"].dt.strftime("%Y-%m-%d")

print("Satellite coverage:", sat_min.date(), "to", sat_max.date())
print("Event days within coverage:", len(events))

# -------------------------------------------------------
# 2) Helper: crop data for plotting
# -------------------------------------------------------
def crop_for_plot(data, lat2d, lon2d, extent):
    if extent is None:
        return data, lat2d, lon2d

    lon_min, lon_max, lat_min, lat_max = extent

    # Case 1: 1D coordinates
    if lon2d.ndim == 1 and lat2d.ndim == 1:
        data_crop = data.sel(
            longitude=slice(lon_min, lon_max),
            latitude=slice(lat_min, lat_max)
        )
        return data_crop, data_crop["latitude"], data_crop["longitude"]

    # Case 2: 2D coordinates
    mask = (
        (lon2d >= lon_min) & (lon2d <= lon_max) &
        (lat2d >= lat_min) & (lat2d <= lat_max)
    )

    rows = np.where(mask.any(axis=1).values)[0]
    cols = np.where(mask.any(axis=0).values)[0]

    if len(rows) == 0 or len(cols) == 0:
        return data, lat2d, lon2d

    r0, r1 = rows.min(), rows.max()
    c0, c1 = cols.min(), cols.max()

    ydim, xdim = data.dims
    data_crop = data.isel({ydim: slice(r0, r1 + 1), xdim: slice(c0, c1 + 1)})
    lon_crop = lon2d.isel({ydim: slice(r0, r1 + 1), xdim: slice(c0, c1 + 1)})
    lat_crop = lat2d.isel({ydim: slice(r0, r1 + 1), xdim: slice(c0, c1 + 1)})

    return data_crop, lat_crop, lon_crop

# -------------------------------------------------------
# 3) Helper: plot one map
# -------------------------------------------------------
def plot_map(data, title, fig_path, vmin=None, vmax=None, cmap=None, norm=None):
    data_plot, lat_plot, lon_plot = crop_for_plot(data, lat, lon, CROP_EXTENT)

    fig, ax = plt.subplots(figsize=(8, 5))

    pm_kwargs = {"shading": "auto"}
    if cmap is not None:
        pm_kwargs["cmap"] = cmap

    if norm is not None:
        pm_kwargs["norm"] = norm
    else:
        pm_kwargs["vmin"] = vmin
        pm_kwargs["vmax"] = vmax

    mesh = ax.pcolormesh(lon_plot, lat_plot, data_plot, **pm_kwargs)

    ax.scatter(
        GOBA_LON, GOBA_LAT, facecolors="none", edgecolors="black", s=90, marker="s", linewidths=1.8, label="Gobabeb"
    )

    ax.scatter(
        CM_LON, CM_LAT, facecolors="none", edgecolors="white", s=90, marker="s", linewidths=1.8, label="Coastal Met"
    )

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(title)
    ax.legend()

    plt.colorbar(mesh, ax=ax, label="FLC (%)")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.show()
    plt.close(fig)

    print("Saved:", fig_path)

# -------------------------------------------------------
# 4) Create mean composites by fog type
# -------------------------------------------------------
mean_maps = {}
day_stacks = {}

for fog_type in FOG_ORDER:
    dates = events.loc[events["fog_type"] == fog_type, "date_str"].tolist()

    if len(dates) == 0:
        print(f"Skipping {fog_type}: no event dates found.")
        continue

    sub = flc.sel(time=dates)

    if sub.sizes.get("time", 0) == 0:
        print(f"Skipping {fog_type}: no matching satellite days found.")
        continue

    day_stacks[fog_type] = sub

    mean_map = sub.mean(dim="time", skipna=True)
    mean_maps[fog_type] = mean_map

    safe_name = fog_type.replace(" ", "_")

    plot_map(
        mean_map,
        title=f"Mean FLC on {fog_type} event days (n={len(dates)})",
        fig_path=FIG_DIR / f"flc_mean_{safe_name}.png",
        vmin=0,
        vmax=MEAN_VMAX
    )


# -------------------------------------------------------
# 5) Difference map: Radiation fog minus Advection fog
# -------------------------------------------------------
if "Radiation fog" in mean_maps and "Advection fog" in mean_maps:
    diff_map = mean_maps["Radiation fog"] - mean_maps["Advection fog"]
    norm = TwoSlopeNorm(vmin=-DIFF_VMAX, vcenter=0.0, vmax=DIFF_VMAX)

    plot_map(
        diff_map,
        title="Difference in mean FLC: Radiation fog minus Advection fog",
        fig_path=FIG_DIR / "flc_diff_mean_Radiation_minus_Advection.png",
        cmap="RdBu_r",
        norm=norm
    )
else:
    print("Difference map not created because one of the required fog types is missing.")


# -------------------------------------------------------
# 6) Simple pixel-wise significance test:
#    Radiation fog vs Advection fog
# -------------------------------------------------------
if "Radiation fog" in day_stacks and "Advection fog" in day_stacks:
    rad = day_stacks["Radiation fog"].values
    adv = day_stacks["Advection fog"].values

    # Welch t-test at each pixel
    t_stat, p_val = ttest_ind(rad, adv, axis=0, equal_var=False, nan_policy="omit")

    # Difference map
    diff_map = mean_maps["Radiation fog"] - mean_maps["Advection fog"]

    # Mask difference map where p >= 0.05
    diff_sig = diff_map.where(p_val < 0.05)

    # Save p-values as DataArray with same coords as diff_map
    p_map = xr.DataArray(
        p_val,
        coords=diff_map.coords,
        dims=diff_map.dims,
        name="p_value"
    )

    # Plot masked significant difference map
    norm = TwoSlopeNorm(vmin=-DIFF_VMAX, vcenter=0.0, vmax=DIFF_VMAX)

    plot_map(
        diff_sig,
        title="Significant difference in mean FLC: Radiation fog minus Advection fog (p < 0.05)",
        fig_path=FIG_DIR / "flc_diff_mean_Radiation_minus_Advection_sig.png",
        cmap="RdBu_r",
        norm=norm
    )

    # Optional: save p-value map
    p_map.to_netcdf("data/data_derived/flc_diff_Radiation_minus_Advection_pvalues.nc")
    print("Saved: data/data_derived/flc_diff_Radiation_minus_Advection_pvalues.nc")

else:
    print("Significance test not run because one of the required fog types is missing.")