import pickle




trip_id_based_route = pickle.load(open("Filtered_Data/interpolated/trip_id_based_route.pkl", "rb"))
bus_stops = pickle.load(open("Filtered_Data/bus_stops.pkl", "rb"))
bus_routes = pickle.load(open("Filtered_Data/bus_routes.pkl", "rb"))



route_id = 330011  # 430011
trip_ids = list(trip_id_based_route[route_id].keys())


for trip_id in trip_ids:
  stops = set()
  bus_trip_id_data = trip_id_based_route[route_id][trip_id]
  
  for key, val in bus_trip_id_data.items():
    if val[6]:
      stops.add(val[7])
  print(f'trip id {trip_id}\nnum of stops {len(stops)}')

# sort by time
