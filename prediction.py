import argparse
import pickle
import joblib
from collections import defaultdict
from helper_func import haversine, time_to_seconds
import numpy as np

# (33.39973068237305, 35.14744186401367, 0, 14.99999942779541, 330011, 14953306, True, 3108, 0, True, 7832, 0)
from bisect import bisect_right
import random
import matplotlib.pyplot as plt
from tqdm import tqdm
from pathlib import Path


def candle_error_plot(
    distance_time_error,
    n_bins=10,
    save_path="error_plot.svg",
    title="Prediction Error",
    stop_distances=None,
):

    data = np.asarray(distance_time_error, dtype=float)

    distances = data[:, 0] / 1000  # km
    errors = data[:, 1] / 60  # minutes

    # ------------------------------------------------
    # Create equal-sample bins
    # ------------------------------------------------

    bins = np.percentile(distances, np.linspace(0, 100, n_bins + 1))

    # Remove duplicate edges
    bins = np.unique(bins)

    bin_centers = []
    maes = []
    rmses = []
    stds = []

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

    if stop_distances is not None:
        for stop_id, stop_distance in stop_distances.items():
            plt.axvline(
                stop_distance / 1000,  # meters -> km
                linestyle=":",
                alpha=0.5,
            )

    plt.axhline(0, linestyle="--")

    plt.xlabel("Distance (km)")

    plt.ylabel("Time error (min)")

    plt.title(title)

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.ylim(0, 5)

    plt.savefig(save_path, format="svg", dpi=300, bbox_inches="tight")
    # plt.savefig(save_path, format="png", dpi=300, bbox_inches="tight")

    plt.close()

    print(f"Saved: {save_path}")


def box_error_plot(
    distance_time_error,
    bin_size=250,  # meters
    save_path="error_boxplot.svg",
    title="Prediction Error",
    stop_distances=None,
):

    data = np.asarray(distance_time_error, dtype=float)

    distances_m = data[:, 0]  # meters
    errors_min = data[:, 1] / 60  # seconds -> minutes

    # ------------------------------------------------
    # Create fixed distance bins (250 m)
    # ------------------------------------------------

    min_distance = np.floor(distances_m.min() / bin_size) * bin_size
    max_distance = np.ceil(distances_m.max() / bin_size) * bin_size

    bins = np.arange(min_distance, max_distance + bin_size, bin_size)

    box_data = []
    bin_labels = []

    for i in range(len(bins) - 1):
        mask = (distances_m >= bins[i]) & (distances_m < bins[i + 1])

        if np.sum(mask) == 0:
            continue

        box_data.append(errors_min[mask])

        # center of bin in km
        bin_labels.append((bins[i] + bins[i + 1]) / 2 / 1000)

    # ------------------------------------------------
    # Plot boxplots
    # ------------------------------------------------

    plt.figure(figsize=(14, 6))

    plt.boxplot(box_data, positions=bin_labels, widths=0.15, showfliers=False)

    if stop_distances is not None:
        for stop_id, stop_distance in stop_distances.items():
            plt.axvline(
                stop_distance / 1000,  # meters -> km
                linestyle=":",
                alpha=0.5,
            )

    plt.axhline(0, linestyle="--")

    plt.xlabel("Distance (km)")
    plt.ylabel("Prediction error (min)")

    plt.title(title)

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(save_path, format="svg", dpi=300, bbox_inches="tight")

    plt.savefig(
        save_path.replace(".svg", ".png"), format="png", dpi=300, bbox_inches="tight"
    )

    plt.close()

    print(f"Saved: {save_path}")


def plot_mae_rmse_vs_distance(results, n_bins=10, save_path="mae_rmse_vs_distance.png"):
    """
    Calculate and plot MAE and RMSE as a function of distance.

    Parameters
    ----------
    results : list
        List of [distance, time_error] pairs.
    n_bins : int
        Number of distance bins.
    save_path : str
        Path to save the figure.

    Returns
    -------
    bin_centers : list
        Center distance of each bin.
    mae_values : list
        MAE for each distance bin.
    rmse_values : list
        RMSE for each distance bin.
    """

    data = np.asarray(results, dtype=float)

    distances = data[:, 0]
    errors = data[:, 1]

    # Create distance bins
    bins = np.linspace(distances.min(), distances.max(), n_bins + 1)

    bin_centers = []
    mae_values = []
    rmse_values = []

    for i in range(n_bins):
        mask = (distances >= bins[i]) & (distances < bins[i + 1])

        if np.any(mask):
            bin_error = errors[mask]

            mae = np.mean(np.abs(bin_error))
            rmse = np.sqrt(np.mean(bin_error**2))

            bin_centers.append((bins[i] + bins[i + 1]) / 2)

            mae_values.append(mae)
            rmse_values.append(rmse)

    # Plot
    plt.figure(figsize=(8, 5))

    plt.plot(bin_centers, mae_values, marker="o", label="MAE")

    plt.plot(bin_centers, rmse_values, marker="s", linestyle=None, label="RMSE")

    plt.xlabel("Distance to stop (m)")
    plt.ylabel("Error (seconds)")
    plt.title("MAE and RMSE vs Distance")

    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.show()
    print(f"Saved: {save_path}")

    return bin_centers, mae_values, rmse_values


def plot_binned_error(results, n_bins=10, save_path="distance_error_binned.png"):

    data = np.array(results)

    distance = data[:, 0]
    error = data[:, 1]

    bins = np.linspace(distance.min(), distance.max(), n_bins + 1)

    centers = []
    means = []
    stds = []

    for i in range(n_bins):
        mask = (distance >= bins[i]) & (distance < bins[i + 1])

        if np.sum(mask) > 0:
            centers.append((bins[i] + bins[i + 1]) / 2)
            means.append(np.mean(error[mask]))
            stds.append(np.std(error[mask]))

    plt.figure(figsize=(8, 5))

    plt.errorbar(centers, means, yerr=stds, marker="o", capsize=4)

    plt.xlabel("Distance to stop (m)")
    plt.ylabel("Time error (s)")
    plt.title("Mean Arrival Time Error vs Distance")

    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def get_surrounding_stop(
    bus_s, stop_positions, before_stop_graph, stop_graph, distance_filter=150
):
    """
    Parameters
    ----------
    bus_s : float
        Distance of the bus from the start of the route (meters).

    stop_positions : dict
        {
            stop_id: cumulative_distance
        }
        Must be sorted by cumulative distance.

    Returns
    -------
    dict
        {
            "previous_stop": ...,
            "next_stop": ...,
            "distance_from_previous": ...,
            "distance_to_next": ...
        }

    Distances are in meters.
    """

    stop_ids = list(stop_positions.keys())
    stop_distances = list(stop_positions.values())

    idx = bisect_right(stop_distances, bus_s)

    # Bus is before the first stop
    if idx == 0:
        relative_distance = stop_distances[0] - bus_s
        next_id = stop_ids[0]
        if abs(relative_distance) < 150:
            return {
                "stop_id": next_id,
                "relative_distance": relative_distance,
                "model": stop_graph[next_id],
            }

        return {
            "stop_id": next_id,
            "relative_distance": relative_distance,
            "model": before_stop_graph[next_id],
        }

    # Bus is after the last stop
    if idx >= len(stop_ids):
        prev_id = stop_ids[-1]
        return {
            "stop_id": prev_id,
            "relative_distance": bus_s - stop_distances[-1],
            "model": stop_graph[prev_id],
        }

    prev_id = stop_ids[idx - 1]
    next_id = stop_ids[idx]

    prev_dist = stop_distances[idx - 1]
    next_dist = stop_distances[idx]

    distance_from_previous = bus_s - prev_dist
    distance_to_next = bus_s - next_dist

    if abs(distance_to_next) < 150:
        return {
            "stop_id": next_id,
            "relative_distance": distance_to_next,
            "model": stop_graph[next_id],
        }

    elif abs(distance_from_previous) < 150:
        return {
            "stop_id": prev_id,
            "relative_distance": distance_from_previous,
            "model": stop_graph[prev_id],
        }

    return {
        "stop_id": next_id,
        "relative_distance": distance_to_next,
        "model": before_stop_graph[next_id],
    }


def point_distance_along_route(lat, lon, route_geometry):
    points = route_geometry["points"]
    route_cum = route_geometry["cum"]

    ref_lat = points[0, 0]

    def to_xy(lat, lon):
        x = lon * np.cos(np.radians(ref_lat))
        y = lat
        return np.array([x, y])

    bus = to_xy(lat, lon)

    best_d = np.inf
    best_s = 0.0

    for i in range(len(points) - 1):
        a = to_xy(points[i, 0], points[i, 1])
        b = to_xy(points[i + 1, 0], points[i + 1, 1])

        ab = b - a
        ap = bus - a

        denom = np.dot(ab, ab)
        if denom < 1e-12:
            continue

        t = np.clip(np.dot(ap, ab) / denom, 0.0, 1.0)

        proj = a + t * ab

        d = np.linalg.norm(bus - proj)

        if d < best_d:
            best_d = d

            seg_len = route_cum[i + 1] - route_cum[i]

            best_s = route_cum[i] + t * seg_len

    return best_s


def prepare_route(route_points):
    route_points = np.asarray(route_points)

    route_cum = np.zeros(len(route_points))

    for i in range(1, len(route_points)):
        route_cum[i] = (
            route_cum[i - 1]
            + haversine(
                route_points[i - 1][0],
                route_points[i - 1][1],
                route_points[i][0],
                route_points[i][1],
            )
            * 1000
        )

    return {
        "points": route_points,
        "cum": route_cum,
    }


def calculate_stop_cumulative_distances(route_points, route_stops, bus_stops):
    """
    Calculate cumulative distance along a route for each stop.

    Parameters
    ----------
    route_points : list
        Route polyline points:
        [
            [lat, lon],
            [lat, lon],
            ...
        ]

    route_stops : list
        Stop IDs belonging to this route:
        [
            3156,
            3112,
            ...
        ]

    bus_stops : dict
        {
            stop_id: [lat, lon]
        }

    Returns
    -------
    dict
        {
            stop_id: cumulative_distance_meters
        }
    """

    route_points = np.array(route_points)

    # --------------------------------
    # 1. Calculate cumulative route distance
    # --------------------------------
    route_cum = np.zeros(len(route_points))

    for i in range(1, len(route_points)):
        route_cum[i] = (
            route_cum[i - 1]
            + haversine(
                route_points[i - 1][0],
                route_points[i - 1][1],
                route_points[i][0],
                route_points[i][1],
            )
            * 1000
        )

    # --------------------------------
    # 2. Find cumulative distance of each stop
    # --------------------------------
    stop_distances = {}

    for stop_id in route_stops:
        stop_lat, stop_lon = bus_stops[stop_id]

        closest_idx = min(
            range(len(route_points)),
            key=lambda i: haversine(
                route_points[i][0], route_points[i][1], stop_lat, stop_lon
            ),
        )

        stop_distances[stop_id] = route_cum[closest_idx]

    # --------------------------------
    # 3. Sort in route order
    # --------------------------------
    stop_distances = dict(sorted(stop_distances.items(), key=lambda x: x[1]))

    return stop_distances


def predict_velocity(rbf_info, t, d):
    """
    Predict velocity from saved RBF information.

    Parameters
    ----------
    rbf_info : dict
        Saved RBF dictionary.

    t : float
        Time input (seconds).

    d : float
        Distance from stop (meters).

    Returns
    -------
    float
        Predicted velocity.
    """

    if not rbf_info["validation"]:
        return None

    model = rbf_info["model"]

    # normalize inputs
    t_norm = (t - rbf_info["t_mean"]) / rbf_info["t_std"]
    d_norm = (d - rbf_info["d_mean"]) / rbf_info["d_std"]

    # RBF expects shape (N,2)
    x = np.array([[t_norm, d_norm]])

    velocity = model(x)[0]
    velocity = velocity / 3.6  # transform to m/s

    return max(velocity, 0.0)


def trajectory_reconstruction(
    starting_point,
    stop_graph,
    before_stop_graph,
    real_trip_values,
    stop_distances,
    target_time,
    dt=5.0,
    eval=True,
):

    if eval:
        real_route_points = []
        relative_distance_time_error = []
        distance_time_error = []
        for point in real_trip_values:
            t = point[0]
            s = point[1][2]

            real_route_points.append([t, s])

    results = dict()
    time = starting_point[0]
    starting_distance = starting_point[1][2]
    distance = starting_distance
    relative_stop_info = get_surrounding_stop(
        distance, stop_distances, before_stop_graph, stop_graph
    )
    relative_distance_0 = relative_stop_info["relative_distance"]
    relative_distance = relative_distance_0
    velocity = starting_point[1][3] / 3.6

    while time < target_time or eval:
        if velocity == None:
            print("calculation unsuccessful exiting")
            exit()
        """
        if abs(relative_distance) < 25 and velocity < 30:
            stop_id = relative_stop_info["stop_id"]
            val = results.get(stop_id, None)
            if val == None:
                results[stop_id] = [time,0]
            else:
                results[stop_id][1] = time
        """

        distance = distance + velocity * dt
        relative_distance = relative_distance + velocity * dt
        time += dt

        if abs(relative_distance_0) < 150 and relative_distance > 150:
            relative_stop_info = get_surrounding_stop(
                distance, stop_distances, before_stop_graph, stop_graph
            )
            relative_distance_0 = relative_stop_info["relative_distance"]
            relative_distance = relative_distance_0
            # print('distance from stop',relative_stop_info["relative_distance"])
            # print('stop id',relative_stop_info["stop_id"])

        elif relative_distance_0 < -150 and relative_distance > -150:
            relative_stop_info = get_surrounding_stop(
                distance, stop_distances, before_stop_graph, stop_graph
            )
            relative_distance_0 = relative_stop_info["relative_distance"]
            relative_distance = relative_distance_0
            # print("distance from stop", relative_stop_info["relative_distance"])
            # print("stop id", relative_stop_info["stop_id"])

        if eval:
            if len(real_route_points) > 0:
                real_point_distance = real_route_points[0][1]
                distance_diff = distance - real_point_distance
                if abs(distance_diff) < 5:
                    real_point_time = real_route_points[0][0]
                    """
                    if distance - starting_distance > 9000:
                        print(
                            distance,
                            real_point_time,
                            starting_distance,
                            starting_point[0],
                            sep = '\n')
                        continue
                    """
                    relative_distance_time_error.append(
                        [distance - starting_distance, time - real_point_time]
                    )
                    distance_time_error.append([distance, time - real_point_time])
                    del real_route_points[0]
                    # print('remaining real route points ',len(real_route_points))
                elif distance_diff > 0:
                    del real_route_points[0]
            else:
                break

        velocity = predict_velocity(
            relative_stop_info["model"], time, relative_distance
        )
        # print(f'\n\n relative distance from stop : {relative_distance}')
        # print(f'relative stop id : {relative_stop_info["stop_id"]}')
        # print(f'estimated velocity : {velocity}')
    if not eval:
        for key, value in results.items():
            waiting_time = value[1] - value[0]
            if waiting_time < 0:
                waiting_time = 0
            print(f"stop : {key}\nWaiting time : {waiting_time}")

    return distance_time_error, relative_distance_time_error


def plot_distance_error(
    results, n_bins=10, save_path="distance_error.png", statistic="mean"
):
    """
    Plot time error as a function of distance bins and save the figure.

    Parameters
    ----------
    results : list
        List of [distance, error] pairs.
    n_bins : int
        Number of distance bins.
    save_path : str
        Path where the figure will be saved.
    statistic : str
        'mean', 'median', or 'sum' of the errors inside each bin.
    """

    data = np.asarray(results, dtype=float)
    distances = data[:, 0]
    errors = data[:, 1]

    # Create distance bins
    bins = np.linspace(distances.min(), distances.max(), n_bins + 1)
    bin_idx = np.digitize(distances, bins)

    bin_values = []
    bin_centers = []
    widths = []

    for i in range(1, len(bins)):
        mask = bin_idx == i
        if not np.any(mask):
            continue

        if statistic == "mean":
            value = np.mean(errors[mask])
        elif statistic == "median":
            value = np.median(errors[mask])
        elif statistic == "sum":
            value = np.sum(errors[mask])
        else:
            raise ValueError("statistic must be 'mean', 'median', or 'sum'")

        bin_values.append(value)
        bin_centers.append((bins[i - 1] + bins[i]) / 2)
        widths.append(bins[i] - bins[i - 1])

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(bin_centers, bin_values, width=widths, align="center", alpha=0.7)

    ax.set_xlabel("Distance (m)")
    ax.set_ylabel(f"{statistic.capitalize()} Time Error (s)")
    ax.set_title("Distance vs Time Error")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.plot()
    print(f"Figure saved to: {save_path}")


# ----------------------------------------------------------------------
# Sampling config
# ----------------------------------------------------------------------
ROUTE_ID = 330011
BUS_DATA_PATH = "Filtered_Data/non_interpolated/with_distance_trip_id_based_route.pkl"
RESULTS_DIR = Path("results/Velocity")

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
# window). Unlike the LSTM prediction scripts, trips here are keyed by
# real datetime objects (see the __main__ block below), so weekday and
# start time can be read directly off the first timestamp instead of
# needing build_trip_sequence(): key.date().weekday() gives the real
# calendar weekday, key.time() -> time_to_seconds() gives the
# seconds-since-midnight start time.
#
# NOTE: this uses the exact same cache filename convention
# (results/grouped_samples_n<N>.pickle) as the LSTM prediction scripts,
# and points at the same BUS_DATA_PATH / ROUTE_ID. That's deliberate --
# whichever script runs first with a given --samples-per-group creates
# the cache, and the other scripts reuse it, so RBF/velocity,
# LSTM-correction, and direct-LSTM all get evaluated on the identical
# set of trips.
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
        description="Grouped (time-of-day x weekday/weekend) RBF-velocity trajectory-reconstruction evaluation."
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


if __name__ == "__main__":
    args = parse_args()
    samples_per_group = args.samples_per_group

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    bus_data = pickle.load(open(BUS_DATA_PATH, "rb"))

    route_stop_graph = joblib.load(
        open("Filtered_Data/Curves/Velocity/route_stop_graph.joblib", "rb")
    )
    route_before_stop_graph = joblib.load(
        open("Filtered_Data/Curves/Velocity/route_before_stop_graph.joblib", "rb")
    )
    routes_info = pickle.load(open("Filtered_Data/bus_routes.pkl", "rb"))
    bus_stops = pickle.load(open("Filtered_Data/bus_stops.pkl", "rb"))
    print("all data loaded")
    route_id = ROUTE_ID
    stop_graph = route_stop_graph[route_id]
    before_stop_graph = route_before_stop_graph[route_id]

    route_stops = routes_info[route_id][1]
    route_points = routes_info[route_id][0]

    stop_distances = calculate_stop_cumulative_distances(
        route_points, route_stops, bus_stops
    )

    # Shared cache with the LSTM prediction scripts (see docstring on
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
        print("test pool created proceeding to prediction and result evaluation")

        results = []
        relative_results = []

        for test in tqdm(
            test_pool,
            total=len(test_pool),
            desc=f"{day_type} {bucket_name} (foresight={FORESIGHT})",
        ):
            test = test.copy()  # avoid modifying original data

            with tqdm(total=len(test), desc="Points evaluated", leave=False) as pbar:
                while test:
                    first = test.pop(0)

                    result, relative_result = trajectory_reconstruction(
                        first,
                        stop_graph,
                        before_stop_graph,
                        test[:FORESIGHT],
                        stop_distances,
                        0,
                        dt=1,
                        eval=True,
                    )

                    if result is not None:
                        results.extend(result)
                    if relative_result is not None:
                        relative_results.extend(relative_result)

                    pbar.update(1)
                    pbar.refresh()

        # NOTE: filenames keep the "_for_next_<foresight>" stem used by
        # the other methods' result directories, with a
        # "_<day_type>_<bucket>" suffix appended, so per-group results
        # can still be located/compared programmatically.
        suffix = f"{day_type}_{bucket_name}"
        with open(
            RESULTS_DIR
            / f"route_distance_results_for_next_{FORESIGHT}_{suffix}.pickle",
            "wb",
        ) as f:
            pickle.dump(results, f)

        with open(
            RESULTS_DIR
            / f"relative_distance_results_for_next_{FORESIGHT}_{suffix}.pickle",
            "wb",
        ) as f:
            pickle.dump(relative_results, f)

        print(f"Saved evaluation results for {suffix}")
