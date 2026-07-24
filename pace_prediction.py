"""
Prediction/evaluation harness for the pace-based model, structured to
mirror prediction.py's velocity-based evaluation exactly, so the
resulting candle plots are directly comparable to the velocity-model
baseline.

Design choice: rather than re-deriving a brand-new trajectory simulator
around integrate_pace_to_time, this reuses the same fixed-dt Euler
stepping loop as the velocity version. That's intentional -- simulating
a trajectory forward through *real, time-varying* traffic conditions is
an ODE (ds/dt = velocity(t, s)) regardless of whether velocity comes
from the raw velocity surface or from 1/pace(t, s); Euler stepping is
the correct tool for that, not something the pace model needed to
avoid. What the pace model actually fixes is a different problem: the
old relative_time(t, d) regression could be non-monotonic in d. That
issue doesn't apply here since we're forward-simulating step by step,
never querying a relative_time surface directly.

The one real behavioral difference from the velocity version: pace is
floored at min_pace (never zero), so velocity = 1/pace is always
strictly positive and bounded above. The raw velocity model floors at
max(velocity, 0.0) instead, which can let the simulated bus stall
completely if the model predicts ~0. The pace-derived version can't
get stuck the same way.
"""

import pickle
import random

import joblib
import numpy as np
from tqdm import tqdm

from helper_func import time_to_seconds
from prediction import (
    prepare_route,
    calculate_stop_cumulative_distances,
    point_distance_along_route,
    get_surrounding_stop,
    candle_error_plot,
)

def predict_pace(pace_model_dict, t, d, min_pace=1e-3):
    model = pace_model_dict["model"]
    t_n = (t - pace_model_dict["t_mean"]) / pace_model_dict["t_std"]
    d_n = (d - pace_model_dict["d_mean"]) / pace_model_dict["d_std"]
    pace = model(np.array([[t_n, d_n]]))[0]
    return max(pace, min_pace)  # never allow zero/negative pace


def predict_velocity_from_pace(rbf_info, t, d, min_pace=0.02, max_velocity=30.0):
    """
    Convert the fitted pace surface (seconds/meter) into a velocity
    (m/s), so it drops into the same Euler-stepping loop used for the
    raw velocity model.

    min_pace=0.02 -> max velocity of 50 m/s (180 km/h) as an upper
    bound; max_velocity additionally hard-caps it at 30 m/s (108 km/h),
    a saner ceiling for city bus speeds, in case the RBF extrapolates
    into a sparse/off-manifold region and returns a pace near the floor.
    """
    if not rbf_info.get("validation"):
        return None

    pace = predict_pace(rbf_info, t, d, min_pace=min_pace)
    velocity = 1.0 / pace
    return min(velocity, max_velocity)


def trajectory_reconstruction_pace(
    starting_point,
    stop_graph,
    before_stop_graph,
    real_trip_values,
    route_geometry,
    stop_distances,
    target_time,
    dt=5.0,
    eval=True,
    min_pace=0.02,
    max_velocity=30.0,
):
    """
    Same structure/semantics as prediction.py's trajectory_reconstruction,
    with predict_velocity_from_pace substituted for predict_velocity.
    """
    if eval:
        real_route_points = []
        relative_distance_time_error = []
        distance_time_error = []
        for point in real_trip_values:
            t = point[0]
            lat = point[1][0]
            lon = point[1][1]

            s = point_distance_along_route(lat, lon, route_geometry)
            real_route_points.append([t, s])

    results = dict()
    time = starting_point[0]
    starting_distance = point_distance_along_route(
        starting_point[1][0], starting_point[1][1], route_geometry
    )
    distance = starting_distance
    relative_stop_info = get_surrounding_stop(
        distance, stop_distances, before_stop_graph, stop_graph
    )
    relative_distance_0 = relative_stop_info["relative_distance"]
    relative_distance = relative_distance_0

    while time < target_time or eval:
        velocity = predict_velocity_from_pace(
            relative_stop_info["model"],
            time,
            relative_distance,
            min_pace=min_pace,
            max_velocity=max_velocity,
        )

        if velocity is None:
            print("calculation unsuccessful exiting")
            exit()

        if abs(relative_distance) < 25 and velocity < 30:
            stop_id = relative_stop_info["stop_id"]
            val = results.get(stop_id, None)
            if val is None:
                results[stop_id] = [time, 0]
            else:
                results[stop_id][1] = time

        distance = distance + velocity * dt
        relative_distance = relative_distance + velocity * dt
        time += dt

        if abs(relative_distance_0) < 150 and relative_distance > 150:
            relative_stop_info = get_surrounding_stop(
                distance, stop_distances, before_stop_graph, stop_graph
            )
            relative_distance_0 = relative_stop_info["relative_distance"]
            relative_distance = relative_distance_0

        elif relative_distance_0 < -150 and relative_distance > -150:
            relative_stop_info = get_surrounding_stop(
                distance, stop_distances, before_stop_graph, stop_graph
            )
            relative_distance_0 = relative_stop_info["relative_distance"]
            relative_distance = relative_distance_0

        if eval:
            if len(real_route_points) > 0:
                real_point_distance = real_route_points[0][1]
                distance_diff = distance - real_point_distance
                if abs(distance_diff) < 5:
                    real_point_time = real_route_points[0][0]
                    relative_distance_time_error.append(
                        [distance - starting_distance, time - real_point_time]
                    )
                    distance_time_error.append([distance, time - real_point_time])
                    del real_route_points[0]
                elif distance_diff > 0:
                    del real_route_points[0]
            else:
                break

    if not eval:
        for key, value in results.items():
            waiting_time = value[1] - value[0]
            if waiting_time < 0:
                waiting_time = 0
            print(f"stop : {key}\nWaiting time : {waiting_time}")

    return distance_time_error, relative_distance_time_error


if __name__ == "__main__":
    bus_data = pickle.load(
        open("Filtered_Data/small_data_packets/trip_id_based_route.pkl", "rb")
    )

    route_stop_graph_pace = joblib.load(
        open("Filtered_Data/Curves/Time/route_stop_graph_pace.joblib", "rb")
    )
    route_before_stop_graph_pace = joblib.load(
        open("Filtered_Data/Curves/Time/route_before_stop_graph_pace.joblib", "rb")
    )
    routes_info = pickle.load(open("Filtered_Data/bus_routes.pkl", "rb"))
    bus_stops = pickle.load(open("Filtered_Data/bus_stops.pkl", "rb"))
    print("all data loaded")

    route_id = 330011
    stop_graph = route_stop_graph_pace[route_id]
    before_stop_graph = route_before_stop_graph_pace[route_id]

    route_stops = routes_info[route_id][1]
    route_points = routes_info[route_id][0]

    route_geometry = prepare_route(route_points)
    stop_distances = calculate_stop_cumulative_distances(
        route_points, route_stops, bus_stops
    )

    trip_keys = random.sample(
        list(bus_data[route_id].keys()),
        k=min(100, len(bus_data[route_id])),
    )
    trips = {key: bus_data[route_id][key] for key in trip_keys}
    test_pool = []

    for val, d in trips.items():
        sorted_pairs = sorted(d.items())
        test_pool.append(
            [[time_to_seconds(key.time()), item] for key, item in sorted_pairs]
        )

    print("test pool created proceeding to prediction and result evaluation")
    head_away = [1, 5, 10, 20]

    for foresight in head_away:
        results = []
        relative_results = []
        for test in tqdm(test_pool, total=len(test_pool), desc="Trips evaluated"):
            test = test.copy()

            with tqdm(total=len(test), desc="Points evaluated", leave=False) as pbar:
                while test:
                    first = test.pop(0)

                    result, relative_result = trajectory_reconstruction_pace(
                        first,
                        stop_graph,
                        before_stop_graph,
                        test[:foresight],
                        route_geometry,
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

        print("Evaluation finished plotting errors")
        candle_error_plot(
            results,
            bin_size=100,
            save_path=f"results/pace_absolute_distance_error_predicting_next{foresight}.svg",
            title=f"Pace Model: Prediction Error vs Absolute Route Distance for next {foresight} points",
        )

        candle_error_plot(
            relative_results,
            bin_size=100,
            save_path=f"results/pace_relative_distance_error_predicting_next{foresight}.svg",
            title=f"Pace Model: Prediction Error vs Distance Traveled from Start for next {foresight} points",
        )
