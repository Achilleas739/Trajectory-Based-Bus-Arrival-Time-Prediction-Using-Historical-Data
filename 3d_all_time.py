import pickle
from helper_func import (
    stop_ids_with_routes_cross,
    time_between_bus_stops,
    haversine,
    time_to_seconds,
)
from datetime import datetime, timedelta, time
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.ndimage import gaussian_filter
from scipy.interpolate import RBFInterpolator
from statsmodels.nonparametric.smoothers_lowess import lowess
from scipy.signal import find_peaks
from scipy.interpolate import SmoothBivariateSpline
import random as rnd
from sklearn.pipeline import make_pipeline
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.linear_model import Ridge
from pysr import PySRRegressor
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist
import joblib
from collections import defaultdict
from prediction import (
    calculate_stop_cumulative_distances,
    point_distance_along_route,
    predict_velocity,
)
from tqdm import tqdm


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


def time_to_reach_distance(
    first_point,
    first_time,
    target_distance,
    model,
    stop_distance,
    dt=0.5,
    tolerance=2,
    min_velocity=0.5,  # m/s floor -- prevents permanent stalling
):
    """
    Euler integration backward in time until the bus reaches target_distance.
    Returns the crossing time via linear interpolation between the two
    steps that straddle the target, rather than requiring a lucky exact
    landing inside a fixed tolerance band.
    """
    current_time = first_time
    current_distance = first_point[2]

    # if the bus already started before the target, backward stepping
    # (which only ever decreases distance) can never reach it
    if current_distance < target_distance - tolerance:
        return None

    max_iterations = 10000

    for _ in range(max_iterations):
        if abs(current_distance - target_distance) <= tolerance:
            return current_time

        velocity = predict_velocity(
            model, current_time, current_distance - stop_distance
        )
        # floor at a small positive minimum, not 0 -- a hard 0 floor lets
        # the model stall completely if it predicts ~0 in a sparse or
        # extrapolated region, and it then never converges
        velocity = max(velocity, min_velocity)

        prev_distance, prev_time = current_distance, current_time
        current_distance -= velocity * dt
        current_time -= dt

        # detect overshoot: the target fell between this step and the last
        if current_distance <= target_distance <= prev_distance:
            frac = (prev_distance - target_distance) / (
                prev_distance - current_distance
            )
            return prev_time - frac * dt

    return None

def route_fitting(route_id, bus_data, plotting=True, fig_tittle=""):

    smoothing = 10
    MAX_STATIONARY_TIME = 300
    DISTANCE_THRESHOLD = 0.05
    MAX_TIME_GAP = 300
    MAX_SPEED = 25
    DEPARTURE_DISTANCE_THRESHOLD = 30  # meters -- past this, the bus has left the stop
    DEPARTURE_PERSISTENCE = 3  # consecutive points required past the threshold

    data_points = []

    for trip in tqdm(
        bus_data.values(), total=len(bus_data), desc="Filtering trips", unit="trip"
    ):
        # sort strictly by timestamp -- trip.items() isn't guaranteed to be
        # chronological, and if two entries ever share a key, letting
        # Python fall back to comparing `record` can raise or do something
        # unpredictable, so give it an explicit key
        sorted_items = sorted(trip.items(), key=lambda kv: kv[0])

        # find the first point where the bus has actually moved past the
        # origin, rather than trusting the literal first GPS observation
        # (which is often still parked at the terminal). Require several
        # consecutive points past the threshold so a single GPS jitter
        # blip while stationary doesn't get mistaken for departure, then
        # anchor to the START of that run rather than its confirmation
        # point so t=0 isn't biased late.
        reference_seconds = None
        run_start_idx = None
        consecutive = 0

        for idx, (point_time, record) in enumerate(sorted_items):
            if record[2] > DEPARTURE_DISTANCE_THRESHOLD:
                if consecutive == 0:
                    run_start_idx = idx
                consecutive += 1
                if consecutive >= DEPARTURE_PERSISTENCE:
                    reference_seconds = time_to_seconds(
                        sorted_items[run_start_idx][0].time()
                    )
                    break
            else:
                consecutive = 0
                run_start_idx = None

        if reference_seconds is None:
            # bus never left the origin (or never sustained movement) in
            # this trip's data -- skip it
            continue

        trip_bucket = get_trip_schedule_id(reference_seconds)
        if trip_bucket is None:
            continue

        trip_points = []

        for point_time, record in sorted_items:
            current_time = time_to_seconds(point_time.time())
            distance = record[2]

            relative_time = current_time - reference_seconds

            if relative_time < 0:
                continue  # pre-departure dwell points get dropped automatically here

            trip_points.append([current_time, distance, relative_time])

        # -------------------------------
        # Remove long stationary periods
        # -------------------------------
        filtered_points = []

        stationary_start = None
        last_distance = None

        for point_time, distance, t in trip_points:
            if last_distance is not None:
                distance_change = abs(distance - last_distance)

                if distance_change < DISTANCE_THRESHOLD:
                    if stationary_start is None:
                        stationary_start = t

                    if t - stationary_start > MAX_STATIONARY_TIME:
                        continue

                else:
                    stationary_start = None

            filtered_points.append([point_time, distance, t])

            last_distance = distance

        # -------------------------------
        # Remove large GPS time gaps
        # -------------------------------
        gap_filtered = []

        previous_t = None

        for point_time, distance, t in filtered_points:
            if previous_t is not None and t - previous_t > MAX_TIME_GAP:
                continue

            gap_filtered.append([point_time, distance, t])

            previous_t = t

        # -------------------------------
        # Remove speed-implausible points
        # -------------------------------
        final_points = []

        prev_d, prev_t = None, None

        for point_time, distance, t in gap_filtered:
            if prev_d is not None and t != prev_t:
                implied_speed = (distance - prev_d) / (t - prev_t)

                if implied_speed > MAX_SPEED or implied_speed < -5:
                    continue

            final_points.append([point_time, distance, t])

            prev_d, prev_t = distance, t

        data_points.extend(final_points)
    
    print(len(data_points))
    print("upload of points finished proceeding to fitting methods")
    data_points = np.array(data_points, dtype=float)

    model = rbf(
        data_points,
        smoothing,
        plotting=plotting,
        title_text=fig_tittle,
    )

    return model

def rbf(points, smoothing, plotting=True, title_text=""):
    
    safe_title = title_text.replace(" ", "_").replace(":", "-")
    
    print("Proceeding to RBF analysis")

    # ------------------------------------------------------------
    # Extract data
    # ------------------------------------------------------------
    t_vals = points[:, 0]  # time in seconds
    d_vals = points[:, 1]  # distance km
    v_vals = points[:, 2]  # time in seconds

    # ------------------------------------------------------------
    # Filter outliers
    # ------------------------------------------------------------
    d_upper = np.percentile(np.abs(d_vals), 95)

    t_lower = np.percentile(t_vals, 1)
    t_upper = np.percentile(t_vals, 95)

    mask = (np.abs(d_vals) <= d_upper) & (t_vals >= t_lower) & (t_vals <= t_upper)

    t_vals = t_vals[mask]
    d_vals = d_vals[mask]
    v_vals = v_vals[mask]

    # ------------------------------------------------------------
    # Normalize inputs
    # ------------------------------------------------------------
    t_mean = t_vals.mean()
    t_std = t_vals.std()

    d_mean = d_vals.mean()
    d_std = d_vals.std()

    t_norm = (t_vals - t_mean) / t_std
    d_norm = (d_vals - d_mean) / d_std

    X = np.column_stack((t_norm, d_norm))
    """
    print(stop_id)
    print(X.shape)
    print(np.unique(X[:,0]).shape)
    print(np.unique(X[:,1]).shape)
    """
    # ------------------------------------------------------------
    # Fit full RBF (all points are centers)
    # ------------------------------------------------------------
    kernel = "multiquadric"

    model = RBFInterpolator(
        X, v_vals, kernel=kernel, neighbors=1000, epsilon=1.0, smoothing=smoothing
    )

    if plotting:
        # ------------------------------------------------------------
        # Plot surface
        # ------------------------------------------------------------
        t_grid = np.linspace(t_norm.min(), t_norm.max(), 200)

        d_grid = np.linspace(min(d_norm.min(),0), d_norm.max(), 200)

        TT, DD = np.meshgrid(t_grid, d_grid)

        grid = np.column_stack((TT.ravel(), DD.ravel()))

        v_pred = model(grid).reshape(TT.shape)

        v_pred = gaussian_filter(np.clip(v_pred, 0, None), sigma=1)

        # convert axes back to original units
        T_orig = TT * t_std + t_mean
        D_orig = DD * d_std + d_mean

        # ------------------------------------------------------------
        # Convert ONLY for plotting
        # ------------------------------------------------------------
        T_plot = T_orig / 3600.0  # seconds -> hours
        D_plot = D_orig / 1000.0  # meters -> km
        V_plot = v_pred / 60.0  # seconds -> minutes

        t_vals_plot = t_vals / 3600.0
        d_vals_plot = d_vals / 1000.0
        v_vals_plot = v_vals / 60.0

        fig = plt.figure(figsize=(13, 7))

        ax = fig.add_subplot(111, projection="3d")

        ax.plot_surface(T_plot, D_plot, V_plot, cmap="viridis", alpha=0.75)
        
        '''
        ax.scatter(
            t_vals_plot, d_vals_plot, v_vals_plot, color="red", s=4, label="Raw data"
        )
        '''
        
        ax.set_xlabel("Time (hours)")
        ax.set_ylabel("Distance to stop (km)")
        ax.set_zlabel("Relative time from start of segment (min)")

        ax.set_title(f"{title_text}")

        plt.tight_layout()

        plt.savefig(f"Filtered_Data/Curves/Relative_Time/plot3d_rbf_{safe_title}.svg")

        plt.savefig(f"Filtered_Data/Curves/Relative_Time/plot3d_rbf_{safe_title}.png")

        # plt.show()
        plt.close(fig)
    # ------------------------------------------------------------
    # Return everything needed to rebuild later
    # ------------------------------------------------------------
    return {
        "model": model,
        "t_mean": t_mean,
        "t_std": t_std,
        "d_mean": d_mean,
        "d_std": d_std,
        "validation": True,
    }

if __name__ == "__main__":
    
    bus_stops = pickle.load(open("Filtered_Data/bus_stops.pkl", "rb"))
    trips_stop_data = pickle.load(
        open("Filtered_Data/non_interpolated/stops_sorted_points_based_on_route.pkl", "rb")
    )
    routes_info = pickle.load(open("Filtered_Data/bus_routes.pkl", "rb"))
    trips_before_stop_data = pickle.load(
        open(
            "Filtered_Data/non_interpolated/before_stops_sorted_points_based_on_route.pkl",
            "rb",
        )
    )
    route_stop_graph_velocity = joblib.load(
        open("Filtered_Data/Curves/Velocity/route_stop_graph.joblib", "rb")
    )
    route_before_stop_graph_velocity = joblib.load(
        open("Filtered_Data/Curves/Velocity/route_before_stop_graph.joblib", "rb")
    )
    bus_data = pickle.load(
        open("Filtered_Data/non_interpolated/with_distance_trip_id_based_route.pkl", "rb")
    )
    print("data loaded")



    stop_range = 150
    route_id = 330011
    stops_in_route = routes_info[route_id][1]
    print(stops_in_route)
    route_stop_graph = defaultdict(dict)
    route_before_stop_graph = defaultdict(dict)
    routes_stop_distance_info = calculate_stop_cumulative_distances(
        routes_info[route_id][0], routes_info[route_id][1], bus_stops
    )
    print(f"stop distances for route {route_id} calculated")

    model = route_fitting(
        route_id, bus_data[route_id], fig_tittle="Relative time (mins) and Current time (hours) vs route points (km)"
    )


    joblib.dump(
        model,
        f"Filtered_Data/Curves/Relative_Time/route_{route_id}_3d_model.joblib",
    )
