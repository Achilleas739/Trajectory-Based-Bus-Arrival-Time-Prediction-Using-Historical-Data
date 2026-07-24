# Trajectory-Based Bus Arrival Time Prediction Using Historical Data

Predicting bus arrival times from historical GPS trajectory data, using a
pipeline that goes from raw live-tracking dumps to trained models (RBF/curve
fitting, XGBoost, and LSTM variants) and comparative evaluation plots.

## Overview

The project ingests raw historical bus GPS pings, matches them to known
routes and stops, reconstructs clean per-trip trajectories (interpolated and
non-interpolated), and then fits several families of models that predict
either:

- **velocity/pace along the route** as a function of distance and time of
  day, or
- **travel time directly** between an "anchor" point (current time,
  distance, velocity, weekday) and a target point further down the route.

Trained models are evaluated with a shared, grouped-sampling harness (by
weekday/weekend x time-of-day window) so that RBF-based, XGBoost, and LSTM
approaches can be compared on identical trips, with results written out as
candle/error plots.

## Pipeline

The scripts are meant to run roughly in this order:

1. **Route/stop setup** — `bus_routes_and_stops_filter.py` parses
   `bus_routes.geojson` into pickled route/stop lookup tables
   (`Filtered_Data/bus_routes.pkl`, `Filtered_Data/bus_stops.pkl`).
2. **Raw data filtering** — `bus_data_filter.py` / `bus_data_filter_csv.py`
   walk raw live-tracking dumps, match GPS pings to stops/routes, and group
   them by trip ID.
3. **Stop detection & interpolation** — `stop_points_detection.py`,
   `point_sorter.py`, and `interpolation.py` detect when a bus is at a stop,
   sort points along the route, and fill in interpolated positions between
   sparse GPS pings.
4. **Curve fitting** — `2d_fitting_time.py`, `3d_fitting_stops.py`,
   `3d_all_time.py` fit velocity/pace surfaces (RBF interpolation, Gaussian
   processes, symbolic regression via `pysr`, etc.) over distance and time
   of day.
5. **Model training**:
   - `XGBoost.py` — gradient-boosted regression baseline.
   - `lstm_direct.py` — LSTM trained to predict travel time directly between
     an anchor and a target point.
   - `lstm_correction.py` — LSTM trained as a residual correction on top of
     a baseline (RBF) curve.
6. **Prediction & evaluation**:
   - `prediction.py`, `prediction_time.py`, `prediction_time_all_in_one.py`
     — Euler-step trajectory simulation and evaluation for the
     velocity/pace-based models.
   - `lstm_direct_prediction.py`, `lstm_correction_prediction.py` —
     evaluation for the corresponding LSTM models.
   - `pace_prediction.py` — same evaluation harness as `prediction.py`, but
     for the pace-derived (1/pace = velocity) model, which floors pace above
     zero to avoid the raw velocity model's stalling issue.
   - `run_thy_scripts.py` — convenience runner that executes all four
     prediction scripts (sharing a grouped-sample cache) and then
     `plot_em_up.py` to produce the final comparison plots.
7. **Visualization** — `bus_movement.py` (animated trip playback),
   `bus_stop_visualization.py` (stop map), `check_plot.py` / `plot_em_up.py`
   (binned error/candle plots), `bus_stops_counter.py` (per-trip stop
   counts).

`helper_func.py` holds shared utilities (haversine distance, time
conversions, stop-matching, weekday detection, etc.) used throughout the
pipeline.

## Repository Structure

```
.
├── bus_routes_and_stops_filter.py   # Build route/stop lookup tables from GeoJSON
├── bus_data_filter.py               # Filter/match raw GPS pings to routes & stops
├── bus_data_filter_csv.py           # CSV variant of the raw data filter
├── stop_points_detection.py         # Detect bus-at-stop events
├── point_sorter.py                  # Sort trip points along the route
├── interpolation.py                 # Interpolate sparse GPS pings
├── 2d_fitting_time.py               # 2D velocity/pace curve fitting
├── 3d_fitting_stops.py              # 3D surface fitting around stops
├── 3d_all_time.py                   # 3D surface fitting across full routes
├── XGBoost.py                       # XGBoost travel-time model
├── lstm_direct.py                   # LSTM: direct travel-time prediction
├── lstm_direct_prediction.py        # Evaluation for the direct LSTM model
├── lstm_correction.py               # LSTM: residual correction on baseline curve
├── lstm_correction_prediction.py    # Evaluation for the correction LSTM model
├── prediction.py                    # Velocity-based trajectory simulation & eval
├── prediction_time.py               # Time-bucketed prediction & eval
├── prediction_time_all_in_one.py    # Combined time-based prediction & eval
├── pace_prediction.py               # Pace-based trajectory simulation & eval
├── run_thy_scripts.py               # Run all prediction scripts + final plots
├── plot_em_up.py / check_plot.py    # Binned error/candle plot generation
├── bus_movement.py                  # Animated playback of a bus trip
├── bus_stop_visualization.py        # Static map of bus stops
├── bus_stops_counter.py             # Per-trip stop counts
├── helper_func.py                   # Shared utilities (distance, time, matching)
├── requirements.txt                 # Python dependencies
├── Filtered_Data/                   # Processed/cached data (pickled routes,
│                                     # stops, curves, interpolated trajectories)
└── results/                         # Model outputs and comparison plots
    ├── LSTM_Direct/
    ├── LSTM_Correction/
    ├── Time/
    ├── Time_trips/
    ├── Velocity/
    └── comparison/
```

## Requirements

Python dependencies are listed in `requirements.txt`. Core libraries used
across the pipeline include:

- `numpy`, `pandas`, `scipy`, `statsmodels`, `scikit-learn`
- `torch` (LSTM models)
- `xgboost`
- `geopandas`, `shapely`, `pyproj` (geospatial matching/plotting)
- `matplotlib` (plots and animations)
- `pysr` (symbolic regression, used in curve fitting)
- `joblib` (model persistence)

Install with:

```bash
pip install -r requirements.txt
```

> Note: `requirements.txt` was exported from a local/Conda environment and
> includes some platform-specific and unrelated packages; you may prefer to
> hand-pick the libraries above for a clean install.

## Usage

Most scripts expect the pickled route/stop tables and filtered trajectory
data to already exist under `Filtered_Data/` (produced by the filtering and
interpolation steps above) — raw datasets themselves are not included in
this repository.

Run the full prediction + comparison-plot pipeline with:

```bash
python run_thy_scripts.py --samples-per-group 100
```

Use a smaller `--samples-per-group` (e.g. `10`) for a quick smoke test.
Individual prediction scripts (`prediction.py`,
`prediction_time_all_in_one.py`, `lstm_direct_prediction.py`,
`lstm_correction_prediction.py`) can also be run on their own with the same
flag.

## Output

Evaluation results (per-model error statistics and candle/binned error
plots) are written to `results/`, split by model type
(`LSTM_Direct`, `LSTM_Correction`, `Velocity`, `Time`, `Time_trips`) with a
`comparison/` folder for side-by-side plots across all models.
