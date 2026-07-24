import pickle
from collections import defaultdict
from datetime import timedelta
from helper_func import  evolved_bus_on_stops, min_dist_from_stops_dict,stop_waiting_calculation,haversine

bus_data = pickle.load(open("Filtered_Data/small_data_packets/trip_id_based_route.pkl", "rb"))
bus_stops = pickle.load(open("Filtered_Data/bus_stops.pkl", "rb"))
routes_stops = pickle.load(open("Filtered_Data/bus_routes.pkl", "rb"))
delta = 20

#radius_for_bus_stop_recognition = 0.08


def interpolate_points(t1, lat1, lon1, t2, lat2, lon2,values,step_seconds = 20):
    total_seconds = (t2 - t1).total_seconds()
    step = timedelta(seconds=step_seconds)
    current = t1
    velocity = max(values[t1][3],values[t2][3])
    values[current] = (lat1, lon1, haversine(lat1,lon1,lat2,lon2)) + values[t1][3:]
    current = t1 + step
    while current < t2-timedelta(seconds=10) :
        alpha = (current - t1).total_seconds() / total_seconds  # 0 → 1
        lat = lat1 #+ alpha * (lat2 - lat1)
        lon = lon1 #+ alpha * (lon2 - lon1)
        value = (lat, lon, 0) + values[t1][3:]
        values[current] = value
        min_dist_from_stops_dict(bus_stops = bus_stops,routes=routes_stops,record=value,time=current,route_id=route_id,diction=stop_times_min_dist)
        current += step
        break
    t1 = current - step
    total_seconds = (t2 - t1).total_seconds()
    step = timedelta(seconds = 5)
    while current < t2:
        break
        alpha = (current - t1).total_seconds() / total_seconds  # 0 → 1
        lat = lat1   + alpha * (lat2 - lat1)
        lon = lon1   + alpha * (lon2 - lon1)
        value = (lat, lon, values[t1][2], velocity) + values[t1][4:]
        values[current] = value
        min_dist_from_stops_dict(bus_stops = bus_stops,routes=routes_stops,record=value,time=current,route_id=route_id,diction=stop_times_min_dist)
        current += step
    
    value = values[t2]
    
    min_dist_from_stops_dict(bus_stops = bus_stops,routes=routes_stops,record=value,time=t2,route_id=route_id,diction=stop_times_min_dist)
    return


merged_bus_data = defaultdict(dict)
route_trips_stops = defaultdict(dict)
route_stops_info = defaultdict(dict)
bus_data_info = bus_data.items()
for route_id,trips in bus_data_info:
  if route_id != 330011:
    continue
  #print(f'Modifying trips on route: {route_id}')
  route_points = routes_stops[route_id][0]
  for trip_id, val in trips.items():
      stop_times_min_dist = defaultdict(list)
      trip_stops = defaultdict(list)
      values = dict(sorted(val.items()))
      index_keys = list(values.keys())
      for i in range(len(index_keys)-1):
        time1 = index_keys[i]
        time2 = index_keys[i + 1]
        
        
        interpolate_points(time1, values[time1][0], values[time1][1],time2,values[time2][0],values[time2][1],values,step_seconds=delta)
      
      #print(stop_times_min_dist[list(stop_times_min_dist.keys())[4]])
      #exit()
      
      values = dict(sorted(values.items()))
      time_idxs = list(values.keys())
      for stop_id,val in stop_times_min_dist.items():
        #time = val[0]
        #info = values[time]
        #values[time]+=(True,stop_id,0)
        evolved_bus_on_stops(val,values,time_idxs,bus_stops[stop_id],stop_id,trip_stops,route_points)
        #print(time)
        #print(f'{time}\n{val[1]}\n\n')
      sorted_trip_stops = dict(sorted(trip_stops.items(), key=lambda item: item[1][0][0]))
      stop_waiting_calculation(sorted_trip_stops,values,bus_stops)
      bus_data[route_id][trip_id] = values
      #merged_bus_data[route_id].update(values)
      route_trips_stops[route_id][trip_id] = sorted_trip_stops
      exit()
  #print(merged_bus_data[route_id])
  #print(bus_data[route_id][trip_id].values())
  
  '''
  sorted_items = sorted(
      bus_data[route_id].items(),
      key=lambda kv: min(kv[1].keys())
  )
  '''

  #bus_data[route_id] = dict(sorted_items)
  #print(list(bus_data[route_id].keys()))

print('Making the .pickle files')
pickle.dump(bus_data, open("Filtered_Data/interpolated/trip_id_based_route.pkl", "wb"))
pickle.dump(route_trips_stops, open("Filtered_Data/interpolated/stops_trip_based_route.pkl", "wb"))

pickle.dump(merged_bus_data, open("Filtered_Data/interpolated/route_based_merged.pkl", "wb"))

