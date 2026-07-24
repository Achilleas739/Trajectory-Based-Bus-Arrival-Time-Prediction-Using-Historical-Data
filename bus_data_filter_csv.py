from pathlib import Path
import csv
from helper_func import bus_on_stop,route_mismatch
import pickle

GREEN = "\033[92m"
RESET = "\033[0m"
RED = "\033[31m"


input_folder = Path("DataSet/Bus_live_Data/Buses-2025-09")
output_folder = Path("Filtered_Data/small_data_packets/Buses-2025-09")
bus_stops = pickle.load(open("Filtered_Data/bus_stops.pkl", "rb"))
routes_stops = pickle.load(open("Filtered_Data/bus_routes.pkl", "rb"))
output_folder.mkdir(parents=True, exist_ok=True)

radius_for_bus_stop_recognition = 0.02

for file in input_folder.rglob("*.csv"):
    relative_path = file.relative_to(input_folder)
    output_file = output_folder / relative_path

    output_file.parent.mkdir(parents=True, exist_ok=True)
    

    with open(file) as fin, open(output_file, "w", newline="") as fout:
        reader = csv.reader(fin)
        writer = csv.writer(fout)

        header = next(reader)
        writer.writerow(header + ["bus_stop_route_id", "bus_stop_id"])

        for row in reader:
            route_id = int(row[5])
            bearing, lon, lat, speed = [float(x) for x in row[10:]]
            
            if routes_stops.get(route_id,None) == None:
              continue
            
            bus_stop_info = bus_on_stop(
                bus_stops=bus_stops,
                routes_stops=routes_stops,
                lat=lat,
                lon=lon,
                speed=speed,
                route_id=route_id,
                rad=radius_for_bus_stop_recognition,
            )

            writer.writerow(row + [bus_stop_info[0], bus_stop_info[1]])
