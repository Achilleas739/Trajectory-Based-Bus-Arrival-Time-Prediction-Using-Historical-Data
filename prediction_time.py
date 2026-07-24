import argparse
import pickle
import joblib
from collections import defaultdict
from helper_func import time_to_seconds
import numpy as np
import random
import matplotlib.pyplot as plt
from tqdm import tqdm
from pathlib import Path

# ----------------------------------------------------------------------
# Must match training exactly -- this defines which bucket's model
# gets used for a given time-of-day, so any drift from the training
# definition silently pulls predictions from the wrong curve.
# ----------------------------------------------------------------------


def get_trip_schedule_id(current_seconds):
    """
    Assign GPS observations to the scheduled half-hour departure.
    """

    start_seconds = 0 * 3600 + 45 * 60  # 05:45
    end_seconds = 23 * 3600 + 45 * 60  # 23:45

    if current_seconds < start_seconds or current_seconds > end_seconds:
        return None

    diff = current_seconds - start_seconds

    trip_number = diff // 1800  # integer division = floor

    scheduled_seconds = start_seconds + trip_number * 1800

    return scheduled_seconds


def seconds_to_time_str(seconds):
    seconds = int(seconds) % (24 * 3600)

    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60

    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


# ----------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------
def candle_error_plot(
    distance_time_error,
    n_bins=10,
    save_path="error_plot.svg",
    title="Prediction Error",
):
    data = np.asarray(distance_time_error, dtype=float)
    distances = data[:, 0] / 1000  # km
    errors = data[:, 1] / 60  # minutes

    bins = np.percentile(distances, np.linspace(0, 100, n_bins + 1))
    bins = np.unique(bins)

    bin_centers, maes, rmses, stds = [], [], [], []
    for i in range(len(bins) - 1):
        mask = (distances >= bins[i]) & (distances <= bins[i + 1])
        if np.sum(mask) == 0:
            continue
        bin_errors = errors[mask]
        bin_centers.append((bins[i] + bins[i + 1]) / 2)
        maes.append(np.mean(np.abs(bin_errors)))
        rmses.append(np.sqrt(np.mean(bin_errors**2)))
        stds.append(np.std(bin_errors))

    plt.figure(figsize=(12, 5))
    plt.errorbar(bin_centers, rmses, yerr=stds, fmt="o", capsize=4, label="RMSE ± STD")
    plt.plot(bin_centers, maes, marker="s", linestyle=None, label="MAE")
    plt.axhline(0, linestyle="--")
    plt.xlabel("Distance (km)")
    plt.ylabel("Time error (min)")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, format="svg", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


# ----------------------------------------------------------------------
# 1D RBF prediction: distance -> elapsed time since trip start
# ----------------------------------------------------------------------
def predict_elapsed_time(rbf_info, distance):
    if not rbf_info["validation"]:
        return None
    model = rbf_info["model"]
    d_norm = (distance - rbf_info["d_mean"]) / rbf_info["d_std"]
    x = np.array([[d_norm]])
    t = model(x)[0]
    return max(t, 0.0)


def predict_relative_time(starting_point, target_distances, route_model):
    """
    route_model : dict {trip_bucket (float seconds): rbf_info}
    starting_point : [time_seconds, [..., distance, ...]]
    """
    start_seconds = starting_point[0]
    start_distance = starting_point[1][2]

    trip_bucket = get_trip_schedule_id(start_seconds)
    trip_bucket = seconds_to_time_str(trip_bucket)
    if trip_bucket is None:
        return [(d, None) for d in target_distances]

    rbf_info = route_model.get(trip_bucket)
    if rbf_info is None or not rbf_info["validation"]:
        return [(d, None) for d in target_distances]

    t_start = predict_elapsed_time(rbf_info, start_distance)
    if t_start is None:
        return [(d, None) for d in target_distances]

    results = []
    for target_distance in target_distances:
        t_target = predict_elapsed_time(rbf_info, target_distance)
        if t_target is None:
            results.append((target_distance, None))
            continue
        predicted_seconds = start_seconds + (t_target - t_start)
        results.append((target_distance, predicted_seconds))

    return results


# ----------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------
def evaluate_predictions(starting_point, real_trip_values, route_model):
    distance_time_error = []
    relative_distance_time_error = []

    if not real_trip_values:
        return distance_time_error, relative_distance_time_error

    start_distance = starting_point[1][2]
    forward_points = [p for p in real_trip_values if p[1][2] >= start_distance]
    if not forward_points:
        return distance_time_error, relative_distance_time_error

    target_distances = [p[1][2] for p in forward_points]
    predictions = predict_relative_time(starting_point, target_distances, route_model)

    for (target_distance, predicted_time), real_point in zip(
        predictions, forward_points
    ):
        if predicted_time is None:
            continue
        real_time = real_point[0]
        error = predicted_time - real_time
        distance_time_error.append([target_distance, error])
        relative_distance_time_error.append([target_distance - start_distance, error])

    return distance_time_error, relative_distance_time_error


# ----------------------------------------------------------------------
# Sampling config
# ----------------------------------------------------------------------
ROUTE_ID = 330011
BUS_DATA_PATH = "Filtered_Data/non_interpolated/with_distance_trip_id_based_route.pkl"
RESULTS_DIR = Path("results/Time_trips")

DEFAULT_SAMPLES_PER_GROUP = 100  # override with --samples-per-group N
FORESIGHT = 20

# Trip *start-time* windows (in seconds-since-midnight, matching what
# time_to_seconds() already produces for a datetime.time()). Each
# window is sampled separately, and each window is further split into
# weekday vs. weekend, giving 8 groups total.
TIME_BUCKETS = {
    "07-09": (7 * 3600, 9 * 3600),
    "1030-1330": (10.5 * 3600, 13.5 * 3600),
    "1530-1830": (15.5 * 3600, 18.5 * 3600),
    "19-21": (19 * 3600, 21 * 3600),
}


def get_time_bucket(start_t):
    for name, (lo, hi) in TIME_BUCKETS.items():
        if lo <= start_t <= hi:
            return name
    return None


# ----------------------------------------------------------------------
# Grouped sampling -- buckets every trip by (weekday/weekend, start-time
# window). Trips here are keyed by real datetime objects (see main()
# below), so weekday and start time are read directly off the first
# timestamp: key.date().weekday() for the real calendar weekday,
# key.time() -> time_to_seconds() for the seconds-since-midnight start.
#
# NOTE: this uses the exact same cache filename convention
# (results/grouped_samples_n<N>.pickle) as the other prediction
# scripts (2D RBF Time, RBF-velocity, LSTM-correction, direct-LSTM),
# and points at the same BUS_DATA_PATH / ROUTE_ID. Whichever script
# runs first with a given --samples-per-group creates the cache, and
# the rest reuse it, so all methods get evaluated on the identical set
# of trips.
# ----------------------------------------------------------------------
def build_grouped_samples(bus_data, route_id, n_per_group):
    buckets = defaultdict(list)
    skipped = 0

    for trip_key, trip_dict in bus_data[route_id].items():
        if not trip_dict:
            skipped += 1
            continue

        first_ts = min(trip_dict.keys())
        start_t = time_to_seconds(first_ts.time())
        is_weekend = first_ts.weekday() >= 5  # Mon=0 ... Sun=6

        bucket_name = get_time_bucket(start_t)
        if bucket_name is None:
            continue  # trip starts outside all 4 windows of interest

        day_type = "weekend" if is_weekend else "weekday"
        buckets[(day_type, bucket_name)].append(trip_key)

    print(f"Bucketed trips ({skipped} skipped, empty trip data):")
    grouped_samples = {}
    for day_type in ("weekday", "weekend"):
        for bucket_name in TIME_BUCKETS:
            key = (day_type, bucket_name)
            candidates = buckets.get(key, [])
            k = min(n_per_group, len(candidates))
            grouped_samples[key] = random.sample(candidates, k=k)
            print(
                f"  {day_type:>7} {bucket_name}: {len(candidates)} candidates -> sampled {k}"
            )

    return grouped_samples


def build_test_pool(bus_data, route_id, trip_keys):
    trips = {key: bus_data[route_id][key] for key in trip_keys}
    test_pool = []
    for val, d in trips.items():
        sorted_pairs = sorted(d.items())
        test_pool.append(
            [[time_to_seconds(key.time()), item] for key, item in sorted_pairs]
        )
    return test_pool


def parse_args():
    parser = argparse.ArgumentParser(
        description="Grouped (time-of-day x weekday/weekend) 1D RBF (Time_trips) evaluation."
    )
    parser.add_argument(
        "--samples-per-group",
        type=int,
        default=DEFAULT_SAMPLES_PER_GROUP,
        help=(
            "Max trips to sample per (weekday/weekend x time-window) group "
            f"(default: {DEFAULT_SAMPLES_PER_GROUP}). Use a small number "
            "like 10 for a quick smoke test."
        ),
    )
    return parser.parse_args()


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    args = parse_args()
    samples_per_group = args.samples_per_group

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    bus_data = pickle.load(open(BUS_DATA_PATH, "rb"))
    routes_info = pickle.load(open("Filtered_Data/bus_routes.pkl", "rb"))
    bus_stops = pickle.load(open("Filtered_Data/bus_stops.pkl", "rb"))

    route_id = ROUTE_ID
    print("Loading route-level model...")
    route_model_all = joblib.load(
        f"Filtered_Data/Curves/Relative_Time/route_trips_{route_id}_model.joblib"
    )
    route_model = route_model_all[route_id]  # {trip_bucket: rbf_info}
    print(f"Loaded {len(route_model)} bucket models: {sorted(route_model.keys())}")

    # Shared cache with the other prediction scripts (see docstring on
    # build_grouped_samples above).
    samples_path = Path(f"results/grouped_samples_n{samples_per_group}.pickle")

    if samples_path.exists():
        print("grouped samples loaded")
        with open(samples_path, "rb") as f:
            grouped_trip_keys = pickle.load(f)
    else:
        print(
            f"grouped samples not found, creating new samples (n={samples_per_group}/group)"
        )
        grouped_trip_keys = build_grouped_samples(bus_data, route_id, samples_per_group)
        samples_path.parent.mkdir(parents=True, exist_ok=True)
        with open(samples_path, "wb") as f:
            pickle.dump(grouped_trip_keys, f)
        print(f"grouped samples created and saved to {samples_path}")

    for (day_type, bucket_name), trip_keys in grouped_trip_keys.items():
        print(f"\n=== Group: {day_type} {bucket_name} ({len(trip_keys)} trips) ===")
        if not trip_keys:
            print("  -> no trips in this group, skipping.")
            continue

        test_pool = build_test_pool(bus_data, route_id, trip_keys)
        print("Test pool created. Proceeding to prediction and evaluation.")

        results = []
        relative_results = []

        for test in tqdm(
            test_pool, desc=f"{day_type} {bucket_name} (foresight={FORESIGHT})"
        ):
            test = test.copy()
            for i in tqdm(range(len(test)), desc="Points evaluated", leave=False):
                first = test[i]
                future = test[i + 1 : i + 1 + FORESIGHT]
                res, rel_res = evaluate_predictions(first, future, route_model)
                if res:
                    results.extend(res)
                if rel_res:
                    relative_results.extend(rel_res)

        # NOTE: filenames keep the "_for_next_<foresight>" stem used by
        # the other methods' result directories, with a
        # "_<day_type>_<bucket>" suffix appended, so per-group results
        # can still be located/compared programmatically.
        suffix = f"{day_type}_{bucket_name}"

        if results:
            with open(
                RESULTS_DIR
                / f"route_distance_results_for_next_{FORESIGHT}_{suffix}.pickle",
                "wb",
            ) as f:
                pickle.dump(results, f)
        else:
            print(f"No valid predictions for {suffix} (absolute) -- skipping save")

        if relative_results:
            with open(
                RESULTS_DIR
                / f"relative_distance_results_for_next_{FORESIGHT}_{suffix}.pickle",
                "wb",
            ) as f:
                pickle.dump(relative_results, f)
        else:
            print(f"No valid predictions for {suffix} (relative) -- skipping save")

        print(f"Saved evaluation results for {suffix}")


if __name__ == "__main__":
    main()
