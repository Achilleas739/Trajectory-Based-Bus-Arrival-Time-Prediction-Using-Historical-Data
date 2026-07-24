import pickle
from collections import defaultdict
from datetime import timedelta
from helper_func import (
    evolved_bus_on_stops,
    min_dist_from_stops_dict,
    stop_waiting_calculation,
    haversine, 
    get_three_points,
    get_points_before_stop
)


bus_data = pickle.load(
    open("Filtered_Data/small_data_packets/trip_id_based_route.pkl", "rb")
)
bus_stops = pickle.load(open("Filtered_Data/bus_stops.pkl", "rb"))
routes_stops = pickle.load(open("Filtered_Data/bus_routes.pkl", "rb"))
delta = 20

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
    for trip_id, val in trips.items():
        stop_times_min_dist = defaultdict(list)
        trip_stops = defaultdict(list)
        values = dict(sorted(val.items()))
        trip_before_stops = defaultdict(list)
        for time,record in values.items():
            min_dist_from_stops_dict(
            bus_stops = bus_stops,
            routes = routes_stops,
            record = record,
            time = time,
            route_id = route_id,
            diction = stop_times_min_dist
            )
        
        sorted_keys = sorted(stop_times_min_dist, key=lambda k: stop_times_min_dist[k][0])
        routes_stops[route_id][1] = sorted_keys

        # print(stop_times_min_dist[list(stop_times_min_dist.keys())[4]])
        # exit()

        time_idxs = list(values.keys())
        
        for stop_id, val in stop_times_min_dist.items():
            # time = val[0]
            # info = values[time]
            # values[time]+=(True,stop_id,0)
            get_three_points(
                val, values, time_idxs, stop_id, trip_stops
            )
            # print(time)
            # print(f'{time}\n{val[1]}\n\n')
        sorted_trip_stops = dict(
            sorted(trip_stops.items(), key=lambda item: item[1][0][1][0])
        )
        
        get_points_before_stop(sorted_trip_stops, trip_before_stops, time_idxs, values)
        #stop_waiting_calculation(sorted_trip_stops, values)
        #bus_data[route_id][trip_id] = values
        # merged_bus_data[route_id].update(values)
        route_trips_stops[route_id][trip_id] = sorted_trip_stops
        route_trips_before_stops[route_id][trip_id] = trip_before_stops
    # print(merged_bus_data[route_id])
    # print(bus_data[route_id][trip_id].values())

"""
    sorted_items = sorted(
        bus_data[route_id].items(),
        key=lambda kv: min(kv[1].keys())
    )
"""

    # bus_data[route_id] = dict(sorted_items)
    # print(list(bus_data[route_id].keys()))
print("Making the .pickle files")
#pickle.dump(bus_data, open("Filtered_Data/non_interpolated/trip_id_based_route.pkl", "wb"))
pickle.dump(route_trips_stops,open("Filtered_Data/non_interpolated/stops_trip_based_route.pkl", "wb"),)
pickle.dump(route_trips_before_stops,open("Filtered_Data/non_interpolated/before_stops_trip_based_route.pkl", "wb"),)
pickle.dump(routes_stops, open("Filtered_Data/bus_routes.pkl", "wb"),)

# pickle.dump(merged_bus_data, open("Filtered_Data/interpolated/route_based_merged.pkl", "wb"))
