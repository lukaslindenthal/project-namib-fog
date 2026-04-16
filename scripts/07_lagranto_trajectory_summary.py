# -------------------------------------------------------
# SCRIPT: 06_lagranto_trajectory_summary.py
# AUTHOR: Lukas Lindenthal
# DATE: February 2026
# PURPOSE:
#   - Read LAGRANTO backward-trajectory files from data/lagranto/
#   - Save one point-level trajectory table
#   - Save one trajectory-summary table
#   - Join day-level trajectory summaries to the fog-event table
#
# INPUTS:
#   - data/lagranto/lsl_YYYYMMDD_06
#   - data/data_derived/gobabeb_event_days_unique_with_flc.csv
#
# OUTPUTS:
#   - data/data_derived/lagranto_points_2014_2017.csv
#   - data/data_derived/lagranto_traj_summary_2014_2017.csv
#   - data/data_derived/gobabeb_event_days_with_lagranto.csv
#
# NOTES:
#   - Files contain multiple trajectories per day
#   - A new trajectory starts whenever time resets to 0.00
#   - Backward time runs from 0 to -72 hours
# -------------------------------------------------------

from pathlib import Path
import re
import pandas as pd
import numpy as np

# -------------------------------------------------------
# Settings
# -------------------------------------------------------
LAGRANTO_DIR = Path("data/lagranto")
EVENTS_PATH = Path("data/data_derived/gobabeb_event_days_unique_with_flc.csv")
OUT_DIR = Path("data/data_derived")

OUT_DIR.mkdir(parents=True, exist_ok=True)

POINTS_OUT = OUT_DIR / "lagranto_points_2014_2017.csv"
TRAJ_SUMMARY_OUT = OUT_DIR / "lagranto_traj_summary_2014_2017.csv"
DAY_JOINED_OUT = OUT_DIR / "gobabeb_event_days_with_lagranto.csv"

FILE_PATTERN = re.compile(r"lsl_(\d{8})_06$")

# -------------------------------------------------------
# 1) Helper: parse one file into trajectory points
# -------------------------------------------------------
def parse_lagranto_file(path):
    """
    Read one LAGRANTO file and return a list of point rows.
    A new trajectory starts whenever time returns to 0.00.
    """
    match = FILE_PATTERN.match(path.name)
    if not match:
        return []

    date_str = match.group(1)
    file_date = pd.to_datetime(date_str, format="%Y%m%d")

    rows = []
    traj_id = 0

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()

            # Keep only numeric data rows with exactly 8 columns
            if len(parts) != 8:
                continue

            try:
                time = float(parts[0])
                lon = float(parts[1])
                lat = float(parts[2])
                p = float(parts[3])
                TH = float(parts[4])
                RH = float(parts[5])
                T = float(parts[6])
                Q = float(parts[7])
            except ValueError:
                continue

            # Start new trajectory whenever time resets to 0.00
            if time == 0.0:
                traj_id += 1

            rows.append({
                "date": file_date,
                "traj_id": traj_id,
                "time_h": time,
                "lon": lon,
                "lat": lat,
                "p": p,
                "TH": TH,
                "RH": RH,
                "T": T,
                "Q": Q,
            })

    return rows

# -------------------------------------------------------
# 2) Helper: extract one value near a target time
# -------------------------------------------------------
def value_at_time(group, target_time, col):
    """
    Return value from the row nearest to target_time.
    Example target_time = -24, -48, -72
    """
    sub = group.copy()
    sub["dt"] = (sub["time_h"] - target_time).abs()

    if len(sub) == 0:
        return np.nan

    idx = sub["dt"].idxmin()
    return sub.loc[idx, col]


# -------------------------------------------------------
# 3) Read all files into one point-level table
# -------------------------------------------------------
all_rows = []

files = sorted(LAGRANTO_DIR.glob("lsl_*_06"))

print("Files found:", len(files))

for path in files:
    file_rows = parse_lagranto_file(path)
    all_rows.extend(file_rows)

points = pd.DataFrame(all_rows)

points = points.drop_duplicates().reset_index(drop=True)

if points.empty:
    raise ValueError("No trajectory points were read. Please check folder path and file pattern.")

points = points.sort_values(["date", "traj_id", "time_h"]).reset_index(drop=True)
points.to_csv(POINTS_OUT, index=False)

print("Saved point-level table:", POINTS_OUT)
print("Point rows:", len(points))
print("Unique days:", points["date"].nunique())
print("Unique trajectories:", points[["date", "traj_id"]].drop_duplicates().shape[0])

# -------------------------------------------------------
# 4) Build trajectory-summary table
# -------------------------------------------------------
summary_rows = []

for (date, traj_id), group in points.groupby(["date", "traj_id"]):
    group = group.sort_values("time_h").reset_index(drop=True)

    summary_rows.append({
        "date": date,
        "traj_id": traj_id,
        "n_points": len(group),

        # Start position at time 0
        "lon_0h": value_at_time(group, 0, "lon"),
        "lat_0h": value_at_time(group, 0, "lat"),
        "p_0h": value_at_time(group, 0, "p"),

        # Backward positions
        "lon_24h": value_at_time(group, -24, "lon"),
        "lat_24h": value_at_time(group, -24, "lat"),
        "p_24h": value_at_time(group, -24, "p"),

        "lon_48h": value_at_time(group, -48, "lon"),
        "lat_48h": value_at_time(group, -48, "lat"),
        "p_48h": value_at_time(group, -48, "p"),

        "lon_72h": value_at_time(group, -72, "lon"),
        "lat_72h": value_at_time(group, -72, "lat"),
        "p_72h": value_at_time(group, -72, "p"),

        # Simple means along trajectory
        "RH_mean": group["RH"].mean(),
        "Q_mean": group["Q"].mean(),
        "p_mean": group["p"].mean(),
        "T_mean": group["T"].mean(),
    })

traj_summary = pd.DataFrame(summary_rows)
traj_summary.to_csv(TRAJ_SUMMARY_OUT, index=False)

print("Saved trajectory-summary table:", TRAJ_SUMMARY_OUT)
print("Trajectory summaries:", len(traj_summary))

# -------------------------------------------------------
# 5) Build day-level trajectory summary
# -------------------------------------------------------
day_summary = (
    traj_summary.groupby("date")
    .agg(
        n_trajectories=("traj_id", "nunique"),

        lon_24h_mean=("lon_24h", "mean"),
        lat_24h_mean=("lat_24h", "mean"),
        p_24h_mean=("p_24h", "mean"),

        lon_48h_mean=("lon_48h", "mean"),
        lat_48h_mean=("lat_48h", "mean"),
        p_48h_mean=("p_48h", "mean"),

        lon_72h_mean=("lon_72h", "mean"),
        lat_72h_mean=("lat_72h", "mean"),
        p_72h_mean=("p_72h", "mean"),

        RH_mean=("RH_mean", "mean"),
        Q_mean=("Q_mean", "mean"),
        p_mean=("p_mean", "mean"),
        T_mean=("T_mean", "mean"),
    )
    .reset_index()
)

# -------------------------------------------------------
# 6) Join to fog-event table
# -------------------------------------------------------
events = pd.read_csv(EVENTS_PATH, parse_dates=["date"])
events = events.sort_values("date").reset_index(drop=True)

events_with_lagranto = events.merge(day_summary, on="date", how="left")
events_with_lagranto.to_csv(DAY_JOINED_OUT, index=False)

print("Saved day-level joined table:", DAY_JOINED_OUT)
print("Rows in joined table:", len(events_with_lagranto))

# -------------------------------------------------------
# 7) Quick checks
# -------------------------------------------------------
print("\nFirst rows of point-level table:")
print(points.head())

print("\nFirst rows of trajectory-summary table:")
print(traj_summary.head())

print("\nFirst rows of joined event-day table:")
print(events_with_lagranto.head())

print(points.groupby(["date", "traj_id"]).size().head(10))

print(events_with_lagranto["n_trajectories"].notna().sum())
print(events_with_lagranto["fog_type"].value_counts())
print(events_with_lagranto.dropna(subset=["n_trajectories"])["fog_type"].value_counts())

print(
    events_with_lagranto.dropna(subset=["n_trajectories"])
    .groupby("fog_type")[["lat_24h_mean", "lon_24h_mean", "lat_48h_mean", "lon_48h_mean", "RH_mean", "Q_mean"]]
    .median()
)

# only the valid subset without NaN
traj_valid = events_with_lagranto.dropna(subset=["n_trajectories"]).copy()
