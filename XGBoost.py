import os
import pickle
import joblib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error

from helper_func import time_to_seconds, is_weekday


# ============================================================
# CONFIGURATION
# ============================================================

DIR = "results/xgb_results"

os.makedirs(DIR, exist_ok=True)


# Only used at evaluation time now (see build_eval_pairs) -- how far
# ahead a "foresight" pair is allowed to look when checking how well
# the elapsed-time model's predictions translate into travel-time
# forecasts. It plays no role in what the model is trained on.
MAX_HORIZON_SECONDS = 1800  # 30 minutes


# The model predicts elapsed_time (seconds since trip departure) as a
# function of a SINGLE point's own state -- no future point involved.
FEATURES = [
    "current_distance",
    "sin_time",
    "cos_time",
    "weekday",
    "week_type",
    "current_velocity",
]


# ============================================================
# TIME ENCODING
# ============================================================


def encode_time(seconds):

    seconds = seconds % 86400

    angle = 2 * np.pi * seconds / 86400

    return np.sin(angle), np.cos(angle)


# ============================================================
# TRIP CLEANING (ported from the LSTM correction script so both
# models agree on what a trip's departure point and clean sequence
# look like)
# ============================================================

DEPARTURE_DISTANCE_THRESHOLD = 30  # meters -- past this, the bus has left the stop
DEPARTURE_PERSISTENCE = 3  # consecutive points required past the threshold
MAX_STATIONARY_TIME = 300
DISTANCE_THRESHOLD = 0.05
MAX_TIME_GAP = 300
MAX_SPEED = 25


def find_departure_reference(sorted_items):
    """
    Requires several consecutive points past DEPARTURE_DISTANCE_THRESHOLD
    so a single GPS jitter blip while parked doesn't get mistaken for
    departure, then anchors to the START of that run.
    Returns the index into sorted_items of the departure point, or None
    if the bus never sustained movement in this trip's data.
    """
    run_start_idx = None
    consecutive = 0

    for idx, (point_time, record) in enumerate(sorted_items):
        if record[2] > DEPARTURE_DISTANCE_THRESHOLD:
            if consecutive == 0:
                run_start_idx = idx
            consecutive += 1
            if consecutive >= DEPARTURE_PERSISTENCE:
                return run_start_idx
        else:
            consecutive = 0
            run_start_idx = None

    return None


def build_trip_sequence(trip_dict):
    """
    trip_dict: {datetime: [lat, lon, distance, velocity, ...]}

    Returns a list of (datetime, distance, velocity) sorted by time,
    trimmed to start at actual departure (dwell at the terminal
    dropped) and cleaned: long stationary spells, large GPS time gaps,
    and speed-implausible jumps removed.

    Returns [] if the trip never departs.
    """
    sorted_items = sorted(trip_dict.items(), key=lambda kv: kv[0])

    departure_idx = find_departure_reference(sorted_items)
    if departure_idx is None:
        return []

    sorted_items = sorted_items[departure_idx:]

    raw_seq = [(t, rec[2], rec[3]) for t, rec in sorted_items]

    # -------------------------------
    # Remove long stationary periods
    # -------------------------------
    stationary_filtered = []
    stationary_start = None
    last_distance = None

    for point in raw_seq:
        t, distance, velocity = point
        t_seconds = time_to_seconds(t.time())
        if last_distance is not None:
            distance_change = abs(distance - last_distance)
            if distance_change < DISTANCE_THRESHOLD:
                if stationary_start is None:
                    stationary_start = t_seconds
                if t_seconds - stationary_start > MAX_STATIONARY_TIME:
                    continue
            else:
                stationary_start = None

        stationary_filtered.append(point)
        last_distance = distance

    # -------------------------------
    # Remove large GPS time gaps
    # -------------------------------
    gap_filtered = []
    previous_t = None

    for point in stationary_filtered:
        t = point[0]
        t_seconds = time_to_seconds(t.time())
        if previous_t is not None and t_seconds - previous_t > MAX_TIME_GAP:
            continue
        gap_filtered.append(point)
        previous_t = t_seconds

    # -------------------------------
    # Remove speed-implausible points
    # -------------------------------
    final_seq = []
    prev_d, prev_t = None, None

    for point in gap_filtered:
        t, distance, velocity = point
        t_seconds = time_to_seconds(t.time())
        if prev_d is not None and t_seconds != prev_t:
            implied_speed = (distance - prev_d) / (t_seconds - prev_t)
            if implied_speed > MAX_SPEED or implied_speed < -5:
                continue
        final_seq.append(point)
        prev_d, prev_t = distance, t_seconds

    return final_seq


# ============================================================
# DATASET CREATION -- ONE ROW PER POINT, NO FORESIGHT
#
# Each row is a single point's own state; the target is
# elapsed_time = (that point's time-of-day) - (trip's departure
# time-of-day). No future point is ever used to build a training row.
# ============================================================


def create_dataset(trips):

    print("Building dataset...")

    rows = []

    for trip in trips.values():
        seq = build_trip_sequence(trip)

        if len(seq) < 2:
            continue

        departure_time_obj, _, _ = seq[0]

        departure_seconds = time_to_seconds(departure_time_obj.time())

        for time_obj, distance, velocity in seq:
            t_seconds = time_to_seconds(time_obj.time())

            elapsed_time = t_seconds - departure_seconds

            if elapsed_time < 0:
                # Trip crossed midnight -- can't reliably compute
                # elapsed time this way, so skip the point.
                continue

            week_type, weekday = is_weekday(time_obj)

            sin_t, cos_t = encode_time(t_seconds)

            rows.append(
                [
                    distance,
                    sin_t,
                    cos_t,
                    weekday,
                    week_type,
                    velocity,
                    elapsed_time,
                ]
            )

    columns = FEATURES + ["elapsed_time"]

    df = pd.DataFrame(rows, columns=columns)

    print(f"Final samples: {len(df):,}")

    return df


# ============================================================
# TRAIN MODEL
# ============================================================


def train_model(train_df):

    X = train_df[FEATURES]
    y = train_df["elapsed_time"]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.1, random_state=42
    )

    model = XGBRegressor(
        n_estimators=10000,
        max_depth=10,
        learning_rate=0.002,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        tree_method="hist",
        n_jobs=-1,
        random_state=42,
        early_stopping_rounds=5000,
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=100,
    )

    return model


# ============================================================
# SINGLE-POINT INFERENCE
# ============================================================


def predict_elapsed_time(model, current_time_obj, distance, velocity):
    """
    Predicts elapsed time since trip departure for a single
    (time-of-day, distance, velocity) point. This is the model's
    actual unit of prediction -- everything else (ETA between two
    distances, evaluation, plotting) is built on top of this.
    """

    t_seconds = time_to_seconds(current_time_obj.time())

    week_type, weekday = is_weekday(current_time_obj)

    sin_t, cos_t = encode_time(t_seconds)

    X = pd.DataFrame(
        [
            {
                "current_distance": distance,
                "sin_time": sin_t,
                "cos_time": cos_t,
                "weekday": weekday,
                "week_type": week_type,
                "current_velocity": velocity,
            }
        ]
    )

    return model.predict(X)[0]


def predict_eta(
    model, current_distance, target_distance, current_velocity, current_time_obj
):
    """
    Travel time from current_distance to target_distance is derived
    as the difference of two elapsed-time predictions -- both queried
    at the CURRENT time-of-day, since the target's actual future
    time-of-day isn't known at prediction time. This mirrors how the
    RBF curve is queried in the LSTM correction script.
    """

    elapsed_cur = predict_elapsed_time(
        model, current_time_obj, current_distance, current_velocity
    )

    elapsed_tgt = predict_elapsed_time(
        model, current_time_obj, target_distance, current_velocity
    )

    return elapsed_tgt - elapsed_cur


# ============================================================
# EVALUATION -- FORESIGHT LIVES HERE ONLY
#
# Pairs of points (current -> future, within MAX_HORIZON_SECONDS) are
# built purely to check how well elapsed-time predictions translate
# into travel-time forecasts, and to feed the distance-binned error
# plots. These pairs are never used for training.
#
# VECTORIZED: times_sec within a trip is sorted ascending (seq is
# time-sorted), so the set of eligible future points for each anchor
# is a contiguous slice. np.searchsorted finds the end of that slice
# directly instead of looping+breaking one future point at a time, and
# the distance_delta / avg_speed filters run as numpy boolean masks
# over the whole slice at once instead of per-pair Python `if`s. This
# is numerically identical to the original nested-loop version (same
# conditions, same points kept) -- just not doing it one tuple at a
# time in pure Python, which was the actual bottleneck.
# ============================================================


def build_eval_pairs(trips, max_horizon=MAX_HORIZON_SECONDS):

    cur_distance_all = []
    future_distance_all = []
    distance_delta_all = []
    cur_velocity_all = []
    cur_time_obj_all = []
    travel_time_all = []

    for trip in trips.values():
        seq = build_trip_sequence(trip)
        n = len(seq)
        if n < 2:
            continue

        times_sec = np.array(
            [time_to_seconds(t.time()) for t, _, _ in seq], dtype=np.float64
        )
        distances = np.array([d for _, d, _ in seq], dtype=np.float64)
        time_objs = [t for t, _, _ in seq]  # datetime.time objects -- not vectorizable

        for i in range(n - 1):
            cur_t = times_sec[i]

            j_end = np.searchsorted(times_sec, cur_t + max_horizon, side="right")
            if j_end <= i + 1:
                continue

            travel_time = times_sec[i + 1 : j_end] - cur_t
            future_distance = distances[i + 1 : j_end]
            distance_delta = future_distance - distances[i]

            with np.errstate(divide="ignore", invalid="ignore"):
                avg_speed = np.where(
                    travel_time > 0, distance_delta / travel_time, np.inf
                )

            mask = (travel_time > 0) & (distance_delta > 0) & (avg_speed <= 40)
            if not np.any(mask):
                continue

            n_kept = int(mask.sum())
            cur_distance_all.append(np.full(n_kept, distances[i]))
            future_distance_all.append(future_distance[mask])
            distance_delta_all.append(distance_delta[mask])
            cur_velocity_all.append(np.full(n_kept, seq[i][2]))
            cur_time_obj_all.extend([time_objs[i]] * n_kept)
            travel_time_all.append(travel_time[mask])

    if not cur_distance_all:
        return np.array([]), np.array([]), np.array([]), np.array([]), [], np.array([])

    return (
        np.concatenate(cur_distance_all),
        np.concatenate(future_distance_all),
        np.concatenate(distance_delta_all),
        np.concatenate(cur_velocity_all),
        cur_time_obj_all,
        np.concatenate(travel_time_all),
    )


def evaluate_model(model, test_trips):

    (
        cur_distance,
        future_distance,
        distance_delta,
        cur_velocity,
        cur_time_obj,
        true_travel_time,
    ) = build_eval_pairs(test_trips)

    print(f"Evaluation pairs (foresight, for plotting only): {len(cur_distance):,}")

    if len(cur_distance) == 0:
        raise ValueError(
            "No evaluation pairs were built -- check trip data / cleaning thresholds."
        )

    # sin/cos/weekday/week_type depend only on cur_time_obj -- compute
    # ONCE PER ANCHOR (here: once per pair, since anchor info is already
    # flattened per pair by build_eval_pairs) via vectorized numpy/list
    # comprehensions, instead of rebuilding a fresh single-row DataFrame
    # per pair like the original per-pair loop did.
    t_seconds = np.array([time_to_seconds(t.time()) for t in cur_time_obj])
    sin_t, cos_t = encode_time(t_seconds)
    week_info = [is_weekday(t) for t in cur_time_obj]
    week_type = np.array([w[0] for w in week_info])
    weekday = np.array([w[1] for w in week_info])

    X_cur = pd.DataFrame(
        {
            "current_distance": cur_distance,
            "sin_time": sin_t,
            "cos_time": cos_t,
            "weekday": weekday,
            "week_type": week_type,
            "current_velocity": cur_velocity,
        }
    )[FEATURES]

    X_tgt = X_cur.copy()
    X_tgt["current_distance"] = future_distance

    elapsed_cur = model.predict(X_cur)
    elapsed_tgt = model.predict(X_tgt)

    y_pred = elapsed_tgt - elapsed_cur
    y_true = true_travel_time
    errors = y_pred - y_true

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    print("======================")
    print("RESULTS")
    print(f"MAE : {mae:.2f}s")
    print(f"RMSE: {rmse:.2f}s")
    print("======================")

    return pd.DataFrame(
        {
            "distance_delta": distance_delta,
            "true_time": y_true,
            "prediction": y_pred,
            "error": errors,
        }
    )


# ============================================================
# ERROR PLOT
# ============================================================


def plot_error(results):

    bin_size = 500

    results["bin"] = (results["distance_delta"] // bin_size) * bin_size

    grouped = results.groupby("bin")

    bins = []
    mae = []
    rmse = []

    for b, g in grouped:
        e = g["error"].values

        bins.append(b)

        mae.append(np.mean(np.abs(e)))

        rmse.append(np.sqrt(np.mean(e**2)))

    plt.figure(figsize=(10, 5))

    plt.plot(bins, mae, marker="o")

    plt.xlabel("Distance ahead (m)")

    plt.ylabel("MAE seconds")

    plt.grid()

    plt.savefig(os.path.join(DIR, "mae_distance.png"), dpi=300, bbox_inches="tight")

    plt.close()

    plt.figure(figsize=(10, 5))

    plt.plot(bins, rmse, marker="o")

    plt.xlabel("Distance ahead (m)")

    plt.ylabel("RMSE seconds")

    plt.grid()

    plt.savefig(os.path.join(DIR, "rmse_distance.png"), dpi=300, bbox_inches="tight")

    plt.close()


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    route_id = 330011

    with open(
        "Filtered_Data/non_interpolated/with_distance_trip_id_based_route.pkl", "rb"
    ) as f:
        bus_data = pickle.load(f)

    trips = bus_data[route_id]

    trip_ids = list(trips.keys())

    train_ids, test_ids = train_test_split(trip_ids, test_size=0.2, random_state=42)

    train_trips = {k: trips[k] for k in train_ids}

    test_trips = {k: trips[k] for k in test_ids}

    train_df = create_dataset(train_trips)

    print("Training samples:", len(train_df))

    print("Started training")

    model = train_model(train_df)

    model_path = os.path.join(DIR, "xgb_eta_all_distances.pkl")

    joblib.dump(model, model_path)

    print("Saved:", model_path)

    # Foresight (future-point pairing) only shows up here, for
    # evaluation and plotting -- it never touched training.
    results = evaluate_model(model, test_trips)

    plot_error(results)
