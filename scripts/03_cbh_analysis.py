# -------------------------------------------------------
# SCRIPT: 03_cbh_analysis.py
# AUTHOR: Lukas Lindenthal
# DATE: January 2026
# PURPOSE:
#   - Load CBH time series at Coastal Med (CM) and Gobabeb (GB)
#   - Join CBH to isotope-classified fog event days
#   - Calculate daily median CBH for each event day
#   - Make simple boxplots of CBH by fog type
#   - Save derived table and figures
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
CBH_CM_PATH = Path("data/eCBH_flc/CM_flc_eCBH.nc")
CBH_GB_PATH = Path("data/eCBH_flc/GB_flc_eCBH.nc")

OUT_PATH = Path("data/data_derived/cbh_event_days_daily_metrics.csv")
FIG_DIR = Path("figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

WINDOW_MODE = "night_morning"   # "calendar_day" or "night_morning"
CBH_MIN = 1.0
CBH_MAX = 6000.0

FOG_ORDER = ["Radiation fog", "Mixed fog", "Advection fog"]

# -------------------------------------------------------
# 1) Helper: time window for one event day
# -------------------------------------------------------
def get_window(date, mode):
    d0 = pd.Timestamp(date).normalize()

    if mode == "calendar_day":
        start = d0
        end = d0 + pd.Timedelta(days=1)
    elif mode == "night_morning":
        start = d0 + pd.Timedelta(hours=22)
        end = d0 + pd.Timedelta(days=1, hours=7)
    else:
        raise ValueError("WINDOW_MODE must be 'calendar_day' or 'night_morning'.")

    return start, end

# -------------------------------------------------------
# 2) Helper: load one CBH dataset as a simple table
# -------------------------------------------------------
def load_cbh_table(path):
    ds = xr.open_dataset(path)

    if "time" not in ds.coords:
        raise ValueError(f"{path.name}: coordinate 'time' not found.")
    if "cbh" not in ds.data_vars:
        raise ValueError(f"{path.name}: variable 'cbh' not found.")

    df = ds[["cbh"]].to_dataframe().reset_index()
    df["time"] = pd.to_datetime(df["time"])
    df["cbh"] = pd.to_numeric(df["cbh"], errors="coerce")

    # simple QC
    df = df[df["cbh"].between(CBH_MIN, CBH_MAX)].copy()

    return df

# -------------------------------------------------------
# 3) Helper: summarize one event window
# -------------------------------------------------------
def summarize_window(df, start, end):
    sub = df[(df["time"] >= start) & (df["time"] < end)]

    if len(sub) == 0:
        return {
            "n": 0,
            "median": np.nan,
        }

    return {
        "n": int(len(sub)),
        "median": float(np.nanmedian(sub["cbh"])),
    }

# -------------------------------------------------------
# 4) Load inputs
# -------------------------------------------------------
events = pd.read_csv(EVENTS_PATH, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
cm = load_cbh_table(CBH_CM_PATH)
gb = load_cbh_table(CBH_GB_PATH)

print("Loaded event days:", len(events))
print("CM rows after QC:", len(cm))
print("GB rows after QC:", len(gb))

# -------------------------------------------------------
# 5) Build daily CBH metrics for event days
# -------------------------------------------------------
rows = []

for _, row in events.iterrows():
    date = row["date"]
    fog_type = row["fog_type"]

    start, end = get_window(date, WINDOW_MODE)

    cm_stats = summarize_window(cm, start, end)
    gb_stats = summarize_window(gb, start, end)

    rows.append({
        "date": date,
        "fog_type": fog_type,
        "cm_n": cm_stats["n"],
        "cm_median": cm_stats["median"],
        "gb_n": gb_stats["n"],
        "gb_median": gb_stats["median"],
    })

daily = pd.DataFrame(rows)
daily.to_csv(OUT_PATH, index=False)

print("Saved:", OUT_PATH)
print("\nNon-missing daily medians by fog type:")
print(daily.groupby("fog_type")[["cm_median", "gb_median"]].count())

# -------------------------------------------------------
# 6) Simple boxplot helper
# -------------------------------------------------------
def boxplot_by_fog_type(df, value_col, title, fig_path):
    data = []
    labels = []

    for fog_type in FOG_ORDER:
        vals = df.loc[df["fog_type"] == fog_type, value_col].dropna().values
        if len(vals) > 0:
            data.append(vals)
            labels.append(fog_type)

    if len(data) == 0:
        print("No data for:", value_col)
        return

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.boxplot(data, tick_labels=labels, showfliers=False)
    ax.set_title(title)
    ax.set_ylabel("Cloud base height (m)")
    ax.grid(True, axis="y")

    fig.tight_layout()
    fig.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.show()
    plt.close(fig)

    print("Saved:", fig_path)

# -------------------------------------------------------
# 7) Plot daily median CBH by fog type
# -------------------------------------------------------
window_label = "22:00 to 07:00" if WINDOW_MODE == "night_morning" else "00:00 to 24:00"

boxplot_by_fog_type(
    daily,
    "cm_median",
    f"Coastal Med CBH by fog type (daily median, {window_label})",
    FIG_DIR / "cbh_CM_daily_median_by_fog_type.png",
)

boxplot_by_fog_type(
    daily,
    "gb_median",
    f"Gobabeb CBH by fog type (daily median, {window_label})",
    FIG_DIR / "cbh_GB_daily_median_by_fog_type.png",
)

daily.groupby("fog_type")[["cm_median", "gb_median"]].median()

# # inlcuding the p10 values
# # -------------------------------------------------------
# # SCRIPT: 03_cbh_analysis.py
# # AUTHOR: Lukas Lindenthal
# # DATE: January 2026
# # PURPOSE:
# #   - Load CBH time series at Coastal Med (CM) and Gobabeb (GB)
# #   - Join CBH to isotope-classified fog event days (from derived table)
# #   - Make simple boxplots of CBH by fog_type
# #   - Save derived tables and figures
# # -------------------------------------------------------

# from pathlib import Path
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# import xarray as xr

# # -------------------------------------------------------
# # Settings
# # -------------------------------------------------------
# EVENTS_PATH = Path("data/data_derived/gobabeb_event_days_unique_with_flc.csv")
# CBH_CM_PATH = Path("data/eCBH_flc/CM_flc_eCBH.nc")
# CBH_GB_PATH = Path("data/eCBH_flc/GB_flc_eCBH.nc")

# OUT_PATH = Path("data/data_derived/cbh_event_days_daily_metrics.csv")
# FIG_DIR = Path("figures")
# FIG_DIR.mkdir(parents=True, exist_ok=True)

# WINDOW_MODE = "night_morning"   # "calendar_day" or "night_morning"
# CBH_MIN = 1.0
# CBH_MAX = 6000.0

# FOG_ORDER = ["Radiation fog", "Mixed fog", "Advection fog"]


# # -------------------------------------------------------
# # Helper: time window for one event day
# # -------------------------------------------------------
# def get_window(date, mode):
#     d0 = pd.Timestamp(date).normalize()

#     if mode == "calendar_day":
#         start = d0
#         end = d0 + pd.Timedelta(days=1)
#     elif mode == "night_morning":
#         start = d0 + pd.Timedelta(hours=22)
#         end = d0 + pd.Timedelta(days=1, hours=7)
#     else:
#         raise ValueError("WINDOW_MODE must be 'calendar_day' or 'night_morning'.")

#     return start, end


# # -------------------------------------------------------
# # Helper: load one CBH dataset as simple table
# # -------------------------------------------------------
# def load_cbh_table(path):
#     ds = xr.open_dataset(path)

#     if "time" not in ds.coords:
#         raise ValueError(f"{path.name}: coordinate 'time' not found.")
#     if "cbh" not in ds.data_vars:
#         raise ValueError(f"{path.name}: variable 'cbh' not found.")

#     df = ds[["cbh"]].to_dataframe().reset_index()
#     df["time"] = pd.to_datetime(df["time"])
#     df["cbh"] = pd.to_numeric(df["cbh"], errors="coerce")
#     df = df[df["cbh"].between(CBH_MIN, CBH_MAX)].copy()

#     return df


# # -------------------------------------------------------
# # Helper: summarize one event window
# # -------------------------------------------------------
# def summarize_window(df, start, end):
#     sub = df[(df["time"] >= start) & (df["time"] < end)]

#     if len(sub) == 0:
#         return {
#             "n": 0,
#             "median": np.nan,
#             "p10": np.nan,
#         }

#     return {
#         "n": int(len(sub)),
#         "median": float(np.nanmedian(sub["cbh"])),
#         "p10": float(np.nanpercentile(sub["cbh"], 10)),
#     }


# # -------------------------------------------------------
# # 1) Load inputs
# # -------------------------------------------------------
# events = pd.read_csv(EVENTS_PATH, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
# cm = load_cbh_table(CBH_CM_PATH)
# gb = load_cbh_table(CBH_GB_PATH)

# print("Loaded event days:", len(events))
# print("CM rows after QC:", len(cm))
# print("GB rows after QC:", len(gb))


# # -------------------------------------------------------
# # 2) Build daily CBH metrics for event days
# # -------------------------------------------------------
# rows = []

# for _, row in events.iterrows():
#     date = row["date"]
#     fog_type = row["fog_type"]

#     start, end = get_window(date, WINDOW_MODE)

#     cm_stats = summarize_window(cm, start, end)
#     gb_stats = summarize_window(gb, start, end)

#     rows.append({
#         "date": date,
#         "fog_type": fog_type,
#         "cm_n": cm_stats["n"],
#         "cm_median": cm_stats["median"],
#         "cm_p10": cm_stats["p10"],
#         "gb_n": gb_stats["n"],
#         "gb_median": gb_stats["median"],
#         "gb_p10": gb_stats["p10"],
#     })

# daily = pd.DataFrame(rows)
# daily.to_csv(OUT_PATH, index=False)

# print("Saved:", OUT_PATH)
# print("\nNon-missing daily medians by fog type:")
# print(daily.groupby("fog_type")[["cm_median", "gb_median"]].count())


# # -------------------------------------------------------
# # 3) Simple boxplot helper
# # -------------------------------------------------------
# def boxplot_by_fog_type(df, value_col, title, fig_path):
#     data = []
#     labels = []

#     for fog_type in FOG_ORDER:
#         vals = df.loc[df["fog_type"] == fog_type, value_col].dropna().values
#         if len(vals) > 0:
#             data.append(vals)
#             labels.append(fog_type)

#     if len(data) == 0:
#         print("No data for:", value_col)
#         return

#     fig, ax = plt.subplots(figsize=(8, 4))
#     ax.boxplot(data, labels=labels, showfliers=False)
#     ax.set_title(title)
#     ax.set_ylabel("Cloud base height (m)")
#     ax.grid(True, axis="y")

#     fig.tight_layout()
#     fig.savefig(fig_path, dpi=200, bbox_inches="tight")
#     plt.show()
#     plt.close(fig)

#     print("Saved:", fig_path)


# # -------------------------------------------------------
# # 4) Plot daily median CBH by fog type
# # -------------------------------------------------------
# window_label = "22:00 to 07:00" if WINDOW_MODE == "night_morning" else "00:00 to 24:00"

# boxplot_by_fog_type(
#     daily,
#     "cm_median",
#     f"Coastal Med CBH by fog type (daily median, {window_label})",
#     FIG_DIR / "cbh_CM_daily_median_by_fog_type.png",
# )

# boxplot_by_fog_type(
#     daily,
#     "gb_median",
#     f"Gobabeb CBH by fog type (daily median, {window_label})",
#     FIG_DIR / "cbh_GB_daily_median_by_fog_type.png",
# )