import pickle
import csv
from datetime import datetime,time
from helper_func import bus_on_stop, route_mismatch
from pathlib import Path

GREEN = "\033[92m"
RESET = "\033[0m"
RED = "\033[31m"

radius_for_bus_stop_recognition = 0.02
time_based = {}
id_based = {}
time_based_route = {}
id_based_route = {}
trip_id_based_route = {}

bus_stops = pickle.load(open("Filtered_Data/bus_stops.pkl", "rb"))
routes_stops = pickle.load(open("Filtered_Data/bus_routes.pkl", "rb"))

days_data_counter = {'weekdays':set() ,'weekendays':set()}
v_coutner = 0
folder = Path("DataSet/Bus_live_Data")
i=0
for file in folder.rglob("*"):
    
    if file.is_file():
      i+=1
      if i!= 2:
        pass
      pass
    
    else:
      continue
    
    with open(file) as f:
      next(f)
      data=csv.reader(f)
      print(f'adding data on the hash maps from {file}')
      for row in data:
        if int(row[6]) > 0:
          continue
        route_id = int(row[5])
        if route_id != 330011:
          continue
        if routes_stops.get(route_id,None) == None:
          #print(f'skipped route_id {route_id} that doesnt exist on routes file')
          continue
        veh_id = int(row[2])
        trip_id = int(row[9])
        bearing, long, lat, speed = [float(x) for x in row[10:]]
        speed_to_km = speed * 3.6
        timestamp = datetime.fromisoformat(row[0])
        stamptime = timestamp.time()
        
        '''
        if timestamp.weekday() < 5 and ((stamptime > time(7,0) and time(9,0) > stamptime) or (stamptime > time(13,0) and time(18,0) > stamptime)):
          days_data_counter['weekdays'].add(trip_id)
        elif timestamp.weekday() >= 5:
          days_data_counter['weekendays'].add(trip_id)
        '''
        

        record = (lat,long, 0, speed_to_km, route_id,trip_id)
        #time_based.setdefault(timestamp, {})[veh_id] = record    
        #id_based.setdefault(veh_id, {})[timestamp] = record  
        #time_based_route.setdefault(route_id, {}).setdefault(timestamp, {})[veh_id] = record
        #id_based_route.setdefault(route_id, {}).setdefault(veh_id, {})[timestamp] = record
        trip_id_based_route.setdefault(route_id, {}).setdefault(trip_id, {})[timestamp] = record

'''
print(len(days_data_counter['weekdays']))
print(len(days_data_counter["weekendays"]))
'''
print('Creating the .pickle files')

#pickle.dump(time_based, open("Filtered_Data/small_data_packets/time_based_data.pkl", "wb"))
#pickle.dump(id_based, open("Filtered_Data/small_data_packets/id_based_data.pkl", "wb"))
#pickle.dump(time_based_route, open("Filtered_Data/small_data_packets/time_based_route_data.pkl", "wb"))
#pickle.dump(id_based_route, open("Filtered_Data/small_data_packets/id_based_route_data.pkl", "wb"))
pickle.dump(trip_id_based_route, open("Filtered_Data/small_data_packets/trip_id_based_route.pkl", "wb"))
