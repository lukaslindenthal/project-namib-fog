## Namib Fog Analysis (Gobabeb)

This repository contains the analysis scripts and selected output figures for a fog-classification study at Gobabeb, Namibia. This project is part of the Course _Project in Climate System Remote Sensing_ in the witer term 2025/26.

### Project aim

The project investigates whether isotope-classified fog types, especially **radiation fog**, differ in their association with:
- satellite-derived fog low cloud (FLC),
- cloud base height (CBH),
- and land surface temperature (LST) cooling.

The main goal is to assess whether isotope-classified radiation fog events are likely to be purely local radiative fog events or whether marine low-cloud influence is still common.

### Repository contents

#### `scripts/`
Python scripts used for the analysis.

- `01_isotope_classification.py`  
  Loads isotope data, classifies fog samples, filters Gobabeb fog events, creates one fog type per day, and saves derived event tables.

- `02_flc_analysis.py`  
  Joins daily satellite low-cloud occurrence (FLC) to fog-event days and calculates summary statistics by fog type.

- `02b_flc_analysis_maps.py`  
  Creates optional daily FLC maps for selected case-study dates.

- `03_CloudBaseHeight_analysis.py`  
  Loads cloud base height (CBH) data for Coastal Met and Gobabeb and compares CBH metrics by fog type.

- `05_lst_night_curve_by_fog_type.py`  
  Loads Gobabeb LST data, extracts night-time values, and compares raw LST and LST change by fog type.

- `06_lagranto_trajectory_summary.py`  
  Reads LAGRANTO backward-trajectory files, creates point-level and trajectory-summary tables, and joins daily trajectory metrics to the fog-event table.

- `07_lagranto_pathway_plot.py`  
  Plots simple backward air-mass pathway summaries by fog type using median 24 h, 48 h, and 72 h backward positions, including a zoomed last-24 h pat


#### `figures/`
Output figures from the analysis.

### Data availability

The full input datasets are **not included** in this repository because some data are not publicly shareable.

The scripts use local input data from the following folders:

- `data/Gobabeb_decade-long_isotopes_2H_18O.tab`
- `data/flc_daily_avg_Namib_combined_compressed.nc`
- `data/eCBH_flc/`
- `data/GBB_W_data_2014-2020/`

Only scripts and selected outputs are shared here.

### Notes

- The workflow is script-based and intended to be reproducible.
- Derived tables are written to `data/data_derived/` locally.
- Some scripts require local data files that are not distributed in this repository.