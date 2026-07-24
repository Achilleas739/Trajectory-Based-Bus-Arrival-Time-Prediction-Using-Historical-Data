import pickle
from collections import defaultdict
from datetime import timedelta
from bisect import bisect_right
from tqdm import tqdm
from helper_func import (
    evolved_bus_on_stops,
    min_dist_from_stops_dict,
    stop_waiting_calculation,
    haversine, 
    get_three_points,
    get_points_before_stop
)
from prediction import (
    prepare_route,
    calculate_stop_cumulative_distances,
    point_distance_along_route,
)


def get_surrounding_stop(bus_s, stop_positions, distance_filter=150):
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


    Distances are in meters.
    """

    stop_ids = list(stop_positions.keys())
    stop_distances = list(stop_positions.values())

    idx = bisect_right(stop_distances, bus_s)

    # Bus is before the first stop
    if idx == 0:
        relative_distance = bus_s - stop_distances[0] 
        next_id = stop_ids[0]
        if abs(relative_distance) < distance_filter:
            return {
                "stop_id": next_id,
                "relative_distance": relative_distance,
                "before" : False,
                "after" : False,
            }

        return {
            "stop_id": next_id,
            "relative_distance": relative_distance,
            "before" : True,
            "after" : False
        }

    # Bus is after the last stop
    if idx >= len(stop_ids):
        prev_id = stop_ids[-1]
        return {
            "stop_id": prev_id,
            "relative_distance": bus_s - stop_distances[-1],
            "before" : False,
            "after" : True
            }

    prev_id = stop_ids[idx - 1]
    next_id = stop_ids[idx]

    prev_dist = stop_distances[idx - 1]
    next_dist = stop_distances[idx]

    distance_from_previous = bus_s - prev_dist
    distance_to_next = bus_s - next_dist
    if abs(distance_to_next) < distance_filter:
        return {
            "stop_id": next_id,
            "relative_distance": distance_to_next,
            "before": False,
            "after": False,
        }
    
    elif abs(distance_from_previous) < distance_filter:
        return {
            "stop_id": prev_id,
            "relative_distance": distance_from_previous,
            "before": False,
            "after": False,
        }

    return {
        "stop_id": next_id,
        "relative_distance": distance_to_next,
        "before": True,
        "after": False,
    }



bus_data = pickle.load(open("Filtered_Data/small_data_packets/trip_id_based_route.pkl", "rb"))
bus_stops = pickle.load(open("Filtered_Data/bus_stops.pkl", "rb"))
routes_info = pickle.load(open("Filtered_Data/bus_routes.pkl", "rb"))

print('data loaded')
# radius_for_bus_stop_recognition = 0.08


merged_bus_data = defaultdict(dict)
route_trips_stops = defaultdict(dict)
route_trips_before_stops = defaultdict(dict)
route_stops_info = defaultdict(dict)
bus_data_info = bus_data.items()

for route_id, trips in bus_data_info:
    if route_id != 330011:
        continue
    # print(f'Modifying trips on route: {route_id}')
    
    route_stops = routes_info[route_id][1]
    route_points = routes_info[route_id][0]
    route_geometry = prepare_route(route_points)
    stop_distances = calculate_stop_cumulative_distances(route_points, route_stops, bus_stops)
    print(route_stops)
    print("Number of stops in route:", len(stop_distances))
    #print(stop_distances)
    counter = 0
    for trip_id, val in tqdm(
        trips.items(), total=len(trips), desc=f"Processing route {route_id}"
    ):
    
        trip_stops = defaultdict(list)
        trip_before_stops = defaultdict(list)
        values = dict(sorted(val.items()))

        for time,record in values.items():
            distance = point_distance_along_route(record[0],record[1],route_geometry)
            relative_info = get_surrounding_stop(distance, stop_distances)
            stop_id = relative_info['stop_id']
            print(stop_id)
            before = relative_info['before']
            after = relative_info['after']
            relative_distance = relative_info['relative_distance']
            #print(f'Before : {relative_info["before"]}\nAfter : {relative_info["after"]}\n{relative_info['relative_distance']}')
            new_record = (*record[:2], distance, record[3])
            #print(new_record)
            values[time] = new_record
            relative_record = (*record[:2], relative_distance, record[3])
            if before:
                trip_before_stops[stop_id].append([time, relative_record])
                #print(f'BEFORE stop with relative distance: {relative_distance}')
            elif not after:
                trip_stops[stop_id].append([time, relative_record])
                #print(f"ON stop with relative distance: {relative_distance}")
    
        #print("Detected stops:", trip_stops.keys())
        #print("Before stops:", trip_before_stops.keys())
        
        bus_data[route_id][trip_id] = values
        route_trips_stops[route_id][trip_id] = trip_stops
        route_trips_before_stops[route_id][trip_id] = trip_before_stops



print("Making the .pickle files")
pickle.dump(bus_data, open("Filtered_Data/non_interpolated/with_distance_trip_id_based_route.pkl", "wb"))
pickle.dump(route_trips_stops,open("Filtered_Data/non_interpolated/stops_sorted_points_based_on_route.pkl", "wb"),)
pickle.dump(route_trips_before_stops,open("Filtered_Data/non_interpolated/before_stops_sorted_points_based_on_route.pkl", "wb"),)

