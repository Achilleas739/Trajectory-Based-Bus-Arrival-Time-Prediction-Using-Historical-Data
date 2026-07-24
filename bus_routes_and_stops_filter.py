import pickle
import json
from shapely.geometry import shape
from helper_func import bus_on_stop



with open("DataSet/bus_routes.geojson", "r") as f:
    data = json.load(f)

routes = {
    feature["id"]: [
        feature["geometry"]["coordinates"][0],
        [
            int(s)
            for s in feature["properties"]["STOPS"]
                .strip(" ' ''")
                .split(",")
        if s !=''],
    ]
    for feature in data["features"]
}



pickle.dump(routes, open("Filtered_Data/bus_routes.pkl", "wb"))

with open("DataSet/bus_stops.geojson", "r") as f:
    data = json.load(f)

stops = {
    feature["properties"]["bus_stop_id"]: feature["geometry"]["coordinates"] for feature in data["features"]
}

pickle.dump(stops, open("Filtered_Data/bus_stops.pkl", "wb"))