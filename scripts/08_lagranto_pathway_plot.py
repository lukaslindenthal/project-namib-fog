# -------------------------------------------------------
# SCRIPT: 07_lagranto_pathway_plot.py
# AUTHOR: Lukas Lindenthal
# DATE: February 2026
# PURPOSE:
#   - Plot simple backward-air-mass pathway summaries by fog type
#   - Use median 24h, 48h, and 72h backward positions
#   - Based on the day-level joined trajectory table
# -------------------------------------------------------

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# -------------------------------------------------------
# Settings
# -------------------------------------------------------
INPUT_PATH = Path("data/data_derived/gobabeb_event_days_with_lagranto.csv")
FIG_DIR = Path("figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

OUT_PATH = FIG_DIR / "lagranto_pathways_by_fog_type.png"

GOBA_LON = 15.04
GOBA_LAT = -23.56

CM_LON = 14.62
CM_LAT = -23.05

FOG_ORDER = ["Radiation fog", "Mixed fog", "Advection fog"]
FOG_COLORS = {
    "Radiation fog": "green",
    "Mixed fog": "orange",
    "Advection fog": "blue"
}

# -------------------------------------------------------
# 1) Load data
# -------------------------------------------------------
df = pd.read_csv(INPUT_PATH, parse_dates=["date"])

# Keep only rows that actually have trajectory data
df = df.dropna(subset=["n_trajectories"]).copy()

print("Rows with trajectory data:", len(df))
print("\nEvent days by fog type:")
print(df["fog_type"].value_counts())

# -------------------------------------------------------
# 2) Calculate median pathway positions by fog type
# -------------------------------------------------------
summary = (
    df.groupby("fog_type")
    .agg(
        lon_24h=("lon_24h_mean", "median"),
        lat_24h=("lat_24h_mean", "median"),
        lon_48h=("lon_48h_mean", "median"),
        lat_48h=("lat_48h_mean", "median"),
        lon_72h=("lon_72h_mean", "median"),
        lat_72h=("lat_72h_mean", "median"),
        n_days=("date", "size")
    )
    .reset_index()
)

print("\nMedian pathway summary:")
print(summary)

# -------------------------------------------------------
# 3) Plot
# -------------------------------------------------------
fig = plt.figure(figsize=(9, 7))
ax = plt.axes(projection=ccrs.PlateCarree())

# Simple basemap
ax.add_feature(cfeature.LAND, facecolor="lightgray")
ax.add_feature(cfeature.OCEAN, facecolor="white")
ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
ax.add_feature(cfeature.BORDERS, linewidth=0.5, linestyle=":")

# Plot each fog type
for fog_type in FOG_ORDER:
    row = summary[summary["fog_type"] == fog_type]

    if row.empty:
        continue

    row = row.iloc[0]
    color = FOG_COLORS[fog_type]

    lons = [GOBA_LON, row["lon_24h"], row["lon_48h"], row["lon_72h"]]
    lats = [GOBA_LAT, row["lat_24h"], row["lat_48h"], row["lat_72h"]]

    ax.plot(
        lons, lats,
        color=color,
        linewidth=2.2,
        marker="o",
        markersize=7,
        label=f"{fog_type} (n={int(row['n_days'])})",
        transform=ccrs.PlateCarree()
    )

# Gobabeb marker
ax.scatter(
    GOBA_LON, GOBA_LAT, facecolors="none", edgecolors="black",
    marker="s",
    s=90, linewidths=1.8,
    label="Gobabeb",
    transform=ccrs.PlateCarree()
)

# Add labels for backward times
for fog_type in FOG_ORDER:
    row = summary[summary["fog_type"] == fog_type]
    if row.empty:
        continue

    row = row.iloc[0]

    label_points = [
        (row["lon_24h"], row["lat_24h"], "24 h"),
        (row["lon_48h"], row["lat_48h"], "48 h"),
        (row["lon_72h"], row["lat_72h"], "72 h"),
    ]

    for x, y, txt in label_points:
        ax.text(
            x + 0.05, y + 0.05, txt,
            fontsize=9,
            transform=ccrs.PlateCarree()
        )

# Set map extent
all_lons = [GOBA_LON]
all_lats = [GOBA_LAT]

for _, row in summary.iterrows():
    all_lons.extend([row["lon_24h"], row["lon_48h"], row["lon_72h"]])
    all_lats.extend([row["lat_24h"], row["lat_48h"], row["lat_72h"]])

xmin = min(all_lons) - 1.0
xmax = max(all_lons) + 1.0
ymin = min(all_lats) - 1.0
ymax = max(all_lats) + 1.0

ax.set_extent([xmin, xmax, ymin, ymax], crs=ccrs.PlateCarree())

# Gridlines
gl = ax.gridlines(draw_labels=True, linewidth=0.5, color="gray", alpha=0.5, linestyle="--")
gl.top_labels = False
gl.right_labels = False

ax.set_title("Median backward air-mass pathways by fog type")
ax.legend(loc="best")

fig.tight_layout()
fig.savefig(OUT_PATH, dpi=200, bbox_inches="tight")
plt.show()
plt.close(fig)

print("\nSaved:", OUT_PATH)


# -------------------------------------------------------
# 4) Detailed last-24h pathway plot by fog type
# -------------------------------------------------------
POINTS_PATH = Path("data/data_derived/lagranto_points_2014_2017.csv")
EVENTS_PATH = Path("data/data_derived/gobabeb_event_days_with_lagranto.csv")
OUT_PATH_24H = FIG_DIR / "lagranto_pathways_last24h_by_fog_type.png"

# Load point-level trajectory table
points = pd.read_csv(POINTS_PATH, parse_dates=["date"])

# Load event-day table with fog type
events_day = pd.read_csv(EVENTS_PATH, parse_dates=["date"])

# Keep only dates with trajectory info and fog type
events_day = events_day.dropna(subset=["n_trajectories"]).copy()
events_day = events_day[["date", "fog_type"]].drop_duplicates()

# Merge fog type onto point-level trajectories
points = points.merge(events_day, on="date", how="inner")

# Keep only the last 24 h backward
points_24h = points[(points["time_h"] >= -24) & (points["time_h"] <= 0)].copy()

# Median hourly position by fog type
hourly_median = (
    points_24h.groupby(["fog_type", "time_h"])
    .agg(
        lon=("lon", "median"),
        lat=("lat", "median")
    )
    .reset_index()
)

print("\nHourly median positions for last 24 h:")
print(hourly_median.head())

# -------------------------------------------------------
# Plot last-24h zoomed map
# -------------------------------------------------------
fig = plt.figure(figsize=(9, 7))
ax = plt.axes(projection=ccrs.PlateCarree())

# Basemap
ax.add_feature(cfeature.LAND, facecolor="lightgray")
ax.add_feature(cfeature.OCEAN, facecolor="white")
ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
ax.add_feature(cfeature.BORDERS, linewidth=0.5, linestyle=":")

# Plot each fog type
for fog_type in FOG_ORDER:
    sub = hourly_median[hourly_median["fog_type"] == fog_type].copy()

    if sub.empty:
        continue

    # Sort from -24 to 0 so the line follows time order
    sub = sub.sort_values("time_h")

    color = FOG_COLORS[fog_type]

    ax.plot(
        sub["lon"], sub["lat"],
        color=color,
        linewidth=2.2,
        marker="o",
        markersize=3,
        label=fog_type,
        transform=ccrs.PlateCarree()
    )

    # Mark the -24 h point
    start_row = sub[sub["time_h"] == -24]
    if not start_row.empty:
        x = start_row.iloc[0]["lon"]
        y = start_row.iloc[0]["lat"]
        ax.text(x + 0.03, y + 0.03, "24 h", fontsize=9, transform=ccrs.PlateCarree())

# Gobabeb marker at 0 h
ax.scatter(
    GOBA_LON, GOBA_LAT, facecolors="none", edgecolors="black",
    marker="s",
    s=90, linewidths=1.8,
    label="Gobabeb",
    transform=ccrs.PlateCarree()
)

# Zoom extent based on Gobabeb + all 24h medians
all_lons = [GOBA_LON]
all_lats = [GOBA_LAT]

for fog_type in FOG_ORDER:
    sub = hourly_median[hourly_median["fog_type"] == fog_type]
    all_lons.extend(sub["lon"].tolist())
    all_lats.extend(sub["lat"].tolist())

xmin = min(all_lons) - 0.5
xmax = max(all_lons) + 0.5
ymin = min(all_lats) - 0.5
ymax = max(all_lats) + 0.5

ax.set_extent([xmin, xmax, ymin, ymax], crs=ccrs.PlateCarree())

# Gridlines
gl = ax.gridlines(draw_labels=True, linewidth=0.5, color="gray", alpha=0.5, linestyle="--")
gl.top_labels = False
gl.right_labels = False

ax.set_title("Median backward air-mass pathways by fog type (last 24 h)")
ax.legend(loc="best")

fig.tight_layout()
fig.savefig(OUT_PATH_24H, dpi=200, bbox_inches="tight")
plt.show()
plt.close(fig)

print("\nSaved:", OUT_PATH_24H)


# -------------------------------------------------------
# 5) Combine the two saved trajectory figures into one 2-panel figure
# -------------------------------------------------------
import matplotlib.image as mpimg
from matplotlib.lines import Line2D

FULL_PATH = FIG_DIR / "lagranto_pathways_by_fog_type.png"
ZOOM_PATH = FIG_DIR / "lagranto_pathways_last24h_by_fog_type.png"
COMBINED_PATH = FIG_DIR / "lagranto_pathways_combined.png"

# Load the two saved images
img_full = mpimg.imread(FULL_PATH)
img_zoom = mpimg.imread(ZOOM_PATH)

# Create combined figure
fig, axes = plt.subplots(1, 2, figsize=(14, 8))

axes[0].imshow(img_full)
axes[0].axis("off")
axes[0].set_title("a) 72 h backward pathways", fontsize=12)

axes[1].imshow(img_zoom)
axes[1].axis("off")
axes[1].set_title("b) Last 24 h backward pathways", fontsize=12)

# Shared legend
legend_handles = [
    Line2D([0], [0], color="green", lw=2.5, marker="o", markersize=7, label="Radiation fog"),
    Line2D([0], [0], color="orange", lw=2.5, marker="o", markersize=7, label="Mixed fog"),
    Line2D([0], [0], color="blue", lw=2.5, marker="o", markersize=7, label="Advection fog"),
    Line2D([0], [0], color="black", lw=0, marker="s", markersize=10, label="Gobabeb"),
]

fig.legend(
    handles=legend_handles,
    loc="lower center",
    ncol=4,
    frameon=True,
    bbox_to_anchor=(0.5, 0.02)
)

fig.tight_layout(rect=[0, 0.08, 1, 1])
fig.savefig(COMBINED_PATH, dpi=200, bbox_inches="tight")
plt.show()
plt.close(fig)

print("\nSaved combined figure:", COMBINED_PATH)