import pickle
from math import radians, sin, cos, sqrt, atan2
import csv
import datetime
import numpy as np


def time_to_seconds(t):
    return t.hour * 3600 + t.minute * 60 + t.second + t.microsecond / 1e6

def is_weekday(dt: datetime.datetime) -> tuple:
    ans = dt.weekday()
    return (ans < 5, ans)  # Monday=0, Friday=4


def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0  # km

    lat1 = radians(lat1)
    lon1 = radians(lon1)
    lat2 = radians(lat2)
    lon2 = radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))

    return R * c



def min_dist_from_stops_dict(bus_stops,routes,record,time,route_id,diction):
  
  if routes.get(route_id) is None:
    return
  routes_stops = routes[route_id][1]
  for stop_id in routes_stops:
    if stop_id not in bus_stops:
      continue
    
    lats, lons = bus_stops[stop_id]
    distance = haversine(record[0], record[1], lats, lons)
    info = diction.get(stop_id)
    stop_idx = routes_stops.index(stop_id)
    if stop_idx > 0:
      prev_stop_time = diction[routes_stops[stop_idx-1]][0]
      if prev_stop_time > time:
        continue
    
    if info == None:
      diction[stop_id] = (time,distance)
    elif info[1] > distance:
        diction[stop_id] = (time,distance)
  
  return


def fill_the_next_frames(low_idx, values, appearance, stop_id, time_indexes):
  end = min(low_idx + appearance + 1, len(time_indexes))
  for idx in range (low_idx + 1 , end):
    time = time_indexes[idx]
    values[time] += (True,stop_id,appearance+1)

def get_three_points(min_dist_val, values, time_indexes,stop_id, trip_stops):
  
  min_time = min_dist_val[0]
  time_idx = time_indexes.index(min_dist_val[0])
  right_idx = min(time_idx + 1, len(time_indexes) - 1)
  right_time = time_indexes[right_idx]
  left_idx = max(time_idx - 1, 0)
  left_time = time_indexes[left_idx]
  values[min_time]+=(True,stop_id,0)
  values[right_time]+=(True,stop_id,0)
  values[left_time]+=(True,stop_id,0)
  trip_stops[stop_id] = [((left_time,values[left_time][:4]),(min_time,values[min_time][:4]),(right_time, values[right_time][:4]))]
  if stop_id == 7832:
    print(values[right_time])
    exit()
  return 


def get_points_before_stop(sorted_trip_stops, trip_before_stops, time_idxs, values,option = False):
    stop_items = list(sorted_trip_stops.items())

    prev_right_idx = 0

    for stop_id, stop_data in stop_items:
        left_time = stop_data[0][0][0]
        left_idx = time_idxs.index(left_time)
        if prev_right_idx >= left_idx:
          continue
        else:
          #print('case found', stop_id)
          pass
        # Points between previous stop's right point and this stop's left point
        if left_idx - prev_right_idx <= 0:
          print(left_idx - prev_right_idx)
          print(left_time, time_idxs[prev_right_idx])
        before_points = [(t, values[t][:4]) for t in time_idxs[prev_right_idx:left_idx]]

        trip_before_stops[stop_id] = before_points

        # Update for next iteration
        right_time = stop_data[0][2][0]
        prev_right_idx = time_idxs.index(right_time) + 1

    # Optional: save points after the last stop
    if stop_items and option:
        last_stop_id = stop_items[-1][0]

        after_points = [(t, values[t][:4]) for t in time_idxs[prev_right_idx:]]
        
        
        trip_before_stops[f"{last_stop_id}_after"] = after_points

def evolved_bus_on_stops(min_dist_val, values, time_indexes,stop_info,stop_id, trip_stops,route_points):

  min_time = min_dist_val[0]
  if len(values[min_time]) >= 7:
    if stop_id in values[min_time]:
      return
  time_idx = time_indexes.index(min_dist_val[0])
  
  if min_dist_val[1] <= 0.007:
    diff_idxs, min_time_low, min_time_high, min_time_low_idx = duplicate_check(time_indexes,values,time_idx)
    if diff_idxs > 0:
      if check_appearance(values[min_time]):
        values[min_time_low]+=(True,stop_id,diff_idxs+1)
        trip_stops[stop_id] = [((min_time_low,values[min_time_low][:4]),(min_time_high, values[min_time_high][:4]))]
        fill_the_next_frames(min_time_low_idx, values, diff_idxs, stop_id, time_indexes)
        return
  
  
  after_idx = min(time_idx + 2, len(time_indexes) - 1)
  before_idx = max(time_idx - 2, 0)
  
  s_lat,s_lon = stop_info
  
  
  
  for idx in range(before_idx,after_idx + 1):
    time = time_indexes[idx]
    t_lat, t_lon = values[time][:2]
    distance = haversine(t_lat,t_lon,s_lat,s_lon)
    
    if distance <= 0.007:
      diff_idxs, time_low, time_high, time_low_idx = duplicate_check(time_indexes,values,idx)
      if diff_idxs > 0:
        if check_appearance(values[time]):
          values[time_low]+=(True,stop_id,diff_idxs+1)
          trip_stops[stop_id] = [((min_time_low,values[min_time_low][:4]),(min_time_high, values[min_time_high][:4]))]
          fill_the_next_frames(time_low_idx,values,diff_idxs,stop_id,time_indexes)
          return
  
  right_idx = min(time_idx + 1, len(time_indexes) - 1)
  right_time = time_indexes[right_idx]
  right_time_values = values[right_time]
  right_time_distance = signed_distance_from_stop(right_time_values[0],right_time_values[1],s_lat,s_lon,route_points)
  left_idx = max(time_idx - 1, 0)
  left_time = time_indexes[left_idx]
  left_time_values = values[left_time]
  left_time_distance = signed_distance_from_stop(left_time_values[0],left_time_values[1],s_lat,s_lon,route_points)
  min_time_values = values[min_time]
  min_time_distance = signed_distance_from_stop(min_time_values[0],min_time_values[1],s_lat,s_lon,route_points)
  
  if min_time_distance * left_time_distance < 0:
    values[right_time]+=(True,stop_id,0)
    trip_stops[stop_id] = [((left_time,left_time_values[:4]),(min_time,min_time_values[:4]))]
  
  elif min_time_distance * right_time_distance < 0:
    values[left_time]+=(True,stop_id,0)
    trip_stops[stop_id] = [((min_time,values[min_time][:4]),(right_time,right_time_values[:4]))]
    
  values[min_time]+=(True,stop_id,0)

  return
  
def check_appearance(record):
  if len(record)<7:
    return True
  for i in range(7, len(record)):
    if (i - 7 + 1)%3 == 0:
      if record[i] != 0:
        return False
  return True

def duplicate_check(time_indexes, values, current_index):
    current_coords = values[time_indexes[current_index]][:2]

    low_idx = current_index
    while low_idx - 1 >= 0 and values[time_indexes[low_idx - 1]][:2] == current_coords:
        low_idx -= 1

    high_idx = current_index
    while high_idx + 1 < len(time_indexes) and values[time_indexes[high_idx + 1]][:2] == current_coords:
        high_idx += 1

    return high_idx - low_idx, time_indexes[low_idx], time_indexes[high_idx], low_idx




def bus_on_stop(bus_stops,routes_stops, lat, lon, route_id,rad,values,time):
  if routes_stops.get(route_id) is None:
    #print('you shouldnt see this')
    return (False,-2)
  else:
    #print(routes_stops.get(route_id))
    pass
  min_distance = 10000
  min_id = -1
  for stop_id in routes_stops[route_id][1]:
    if stop_id not in bus_stops:
      continue
    lats, lons = bus_stops[stop_id]
    distance = haversine(lat, lon, lats, lons)
    #print(distance)
    if distance < rad:
      #print('stops found')
      if min_distance>distance:
        min_distance = distance
        min_id = stop_id 

  if min_id == -1:
    return (False,-1)
  return (True,min_id)

      #print(f'stop_id: {stop_id} not found in bus_stops_datasets')
  return(False,-1)
'''
def bus_on_stop2(bus_stops, lat, lon, speed):
    for stop_id, stop_val  in bus_stops.items():
        try:
            lats, lons = stop_val
            distance = haversine(lat, lon, lats, lons)
            if distance < 5 and speed <= 1:
                return (True, stop_id)
            else:
                return (False, -1)
        except:
            # print('stop_id couldnt be found in the bus stop data')
            return (False, -1)

'''
def link_stops_routes(bus_stops , bus_routes):
  routes_stops = bus_routes
  stops_routes = bus_stops
  for stop_id, stop_val in bus_stops.items():
    for route_id, route_val in bus_routes.items():
      for count in range(len(route_val)):
        xy = bus_routes[route_id][count]
        if xy == stop_val:
          print('matching')
          routes_stops[route_id][count].append(stop_id)
          stops_routes[stop_id].append(route_id)
  #print(stops_routes[list(stops_routes.keys())[0]])
  return (routes_stops,stops_routes)
'''
bus_stops = pickle.load(open("Filtered_Data/bus_stops.pkl", "rb"))
bus_routes = pickle.load(open("Filtered_Data/bus_routes.pkl", "rb"))
'''
def link_stops_routes2(bus_stops, bus_routes):
    # Coordinate -> stop_id
    stop_lookup = {
        tuple(stop_coords): stop_id for stop_id, stop_coords in bus_stops.items()
    }

    # stop_id -> list of route_ids
    stops_routes = {stop_id: [] for stop_id in bus_stops}

    # route_id -> route with stop ids attached
    routes_stops = {}
    routes_stops_exclusive = {}
    for route_id, route_points in bus_routes.items():
        routes_stops[route_id] = []
        routes_stops_exclusive[route_id] = []
        for point in route_points:
            point_tuple = tuple(point)

            stop_id = stop_lookup.get(point_tuple)

            if stop_id is not None:
                # Add stop_id to the route point
                routes_stops[route_id].append(list(point) + [stop_id])
                if stop_id not in routes_stops_exclusive[route_id]:
                  routes_stops_exclusive[route_id].append(list(point)+[stop_id])
                # Record that this stop belongs to this route
                if route_id not in stops_routes[stop_id]:
                    stops_routes[stop_id].append(route_id)
            else:
                routes_stops[route_id].append(list(point))
    
    return routes_stops, stops_routes, routes_stops_exclusive
'''
if __name__ == "__main__":
  #link_stops_routes(bus_stops= bus_stops, bus_routes = bus_routes)
  routes_stops,stops_routes, routes_stops_excl = link_stops_routes2(bus_stops=bus_stops, bus_routes=bus_routes)
  print(routes_stops_excl)
  pickle.dump(routes_stops_excl, open("Filtered_Data/routes_linked_to_stops_excl.pkl", "wb"))
'''

def route_mismatch(routes, file):
  with open(file) as f:
    next(f)
    data=csv.reader(f)
    for row in data:
      route_id = int(row[5])
      if routes.get(route_id) == None:
        return True,route_id
  return False,-1


def stop_ids_with_routes_cross(stops,routes,route_id):
  nan_stops = set()
  for stop_id in routes[route_id][1]:
    if stop_id not in list(stops.keys()):
      nan_stops.add(stop_id)
  return nan_stops

def time_until_next_bus_stop(trip_data,current_time):
  for time,val in sorted(trip_data.items()):
    if time < current_time:
      continue
    stop_flag = val[6]
    if stop_flag:
      return time - current_time
  return current_time - current_time

def time_between_bus_stops(current_bus_stop_id,trip_data):
  current_stop_time = 0
  next_stop_time = 0
  flag = False
  for time,val in sorted(trip_data.items()):
    print(val)
    if val[7] == current_bus_stop_id and not flag:
      current_stop_time = time
      flag = True
    elif flag and val[6] :
      #print(f'Next stop id {val[7]}')
      next_stop_time = time
      #print(f'current time {current_stop_time}\nnext stop time {next_stop_time}')
      return next_stop_time - current_stop_time
  return current_stop_time - current_stop_time


def equation_time_waiting(d1,d2,v1,v2,a,T):
  ts1 = a/v1
  ts2 = a/v2
  t1 = (d1 - (a*ts1**2)/2)/v1
  t2 = (d2 - (a*ts2**2)/2)/v2
  to = T - ts1 - ts2 - t1 - t2
  if to < 0:
    return 0,0,0
  return to,t1+ts1,ts2+t2


def time_waiting(t1,p1,s_p,t2,p2):
  a = [1,1.2,1.5,2,2.5,3]
  d1 = haversine(p1[0],p1[1],s_p[0],s_p[1])
  d2 = haversine(s_p[0],s_p[1],p2[0],p2[1])
  v1 = p1[3]
  v2 = p2[3]
  T = (t2 - t1).total_seconds()
  tos = []
  lefts = []
  rights = []
  for i in a:
    to,left,right = equation_time_waiting(d1,d2,v1,v2,i,T)
    tos.append(to)
    lefts.append(left)
    rights.append(right)
  avg_to = sum(tos)/len(tos)
  avg_left = sum(lefts)/len(lefts)
  avg_right = sum(rights)/len(rights)
  return avg_to,avg_left,avg_right



def stop_waiting_calculation(trip_stops,values,bus_stops):

    stop_keys = list(trip_stops.keys())

    for key, value in trip_stops.items():
        
        bus_stop_info = bus_stops[key]
        key_indx = stop_keys.index(key)
        next_key_indx = key_indx + 1
        prev_key_indx = key_indx - 1
        info = value[0]
        distance = 0
        travel_time_until_next_stop = 0
        t_prev = 0
        next_key = -1
        prev_key = -1
        
        if next_key_indx < len(stop_keys):
            next_key = stop_keys[next_key_indx]
            distance = distance_from_next_stop(
                info[1][0], trip_stops[next_key][0][1][0], values
            )

        if prev_key_indx >= 0:
            prev_key = stop_keys[prev_key_indx]
            interm = max(
                (info[0][0] - trip_stops[prev_key][0][-1][0]).total_seconds(), 0
            )
            t_prev = trip_stops[prev_key][2][2] + interm

        left_time = 0
        right_time = 0
        waiting_time = 0

        if len(info) == 2 and info[1][1][:2] == info[0][1][:2]:
            # print('ok')
            waiting_time = (info[1][0] - info[0][0]).total_seconds()

        else:
            t1 = info[0][0]
            p1 = info[0][1][:4]
            s_p = bus_stop_info
            t2 = info[1][0]
            p2 = info[1][1][:4]

            if p1[3] == 0 or p2[3] == 0:
                waiting_time, left_time, right_time = [0, 0, 0]
            else:
                waiting_time, left_time, right_time = time_waiting(
                    t1, p1, s_p, t2, p2
                )

        travel_time_until_next_stop = t_prev + left_time
        trip_stops[key].append((prev_key, next_key))
        trip_stops[key].append((waiting_time, left_time, right_time))
        trip_stops[key].append((travel_time_until_next_stop, distance))
        print(f'waiting time {waiting_time}\ntravel time until next stop {travel_time_until_next_stop}')
    #print(trip_stops[key][-2])



def distance_from_next_stop(current_stop_time,next_stop_time,values):
  sum_distance = 0.
  times = list(values.keys())
  current_indx = times.index(current_stop_time)
  end_indx = times.index(next_stop_time,current_indx)
  for indx in range(current_indx,end_indx+1):
    sum_distance = values[times[indx]][2]
  return sum_distance 


def signed_distance_from_stop(bus_lat, bus_lon, stop_lat, stop_lon, route_points):
    """
    Returns signed distance (km) from stop along route:
    - negative = before stop
    - positive = after stop
    """

    # ---------- 1. build cumulative route distance ----------
    route_cum = [0.0]

    for i in range(1, len(route_points)):
        d = haversine(
            route_points[i - 1][0],
            route_points[i - 1][1],
            route_points[i][0],
            route_points[i][1],
        )
        route_cum.append(route_cum[-1] + d)

    route_cum = np.array(route_cum)

    # ---------- 2. find stop position along route ----------
    stop_idx = min(
        range(len(route_points)),
        key=lambda i: haversine(
            route_points[i][0], route_points[i][1], stop_lat, stop_lon
        ),
    )

    stop_s = route_cum[stop_idx]

    # ---------- 3. project bus onto route ----------
    bus = np.array([bus_lat, bus_lon])

    best_s = 0.0
    best_d = float("inf")

    for i in range(len(route_points) - 1):
        a = np.array(route_points[i])
        b = np.array(route_points[i + 1])

        ab = b - a
        ap = bus - a

        denom = np.dot(ab, ab)
        if denom < 1e-12:
            continue

        t = np.clip(np.dot(ap, ab) / denom, 0, 1)

        proj = a + t * ab

        d = np.linalg.norm(bus - proj)

        if d < best_d:
            best_d = d

            seg_len = route_cum[i + 1] - route_cum[i]
            best_s = route_cum[i] + t * seg_len

    # ---------- 4. signed distance ----------
    return best_s - stop_s