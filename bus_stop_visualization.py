import geopandas as gpd
import pandas as pd
import matplotlib.pyplot as plt
from shapely.geometry import Point
import pickle

loaded_stops = pickle.load(open("DataSet/bus_stops.pkl", "rb"))

# build GeoDataFrame
df = pd.DataFrame(loaded_stops)

geometry = [Point(xy) for xy in zip(df["longitude"], df["latitude"])]

gdf = gpd.GeoDataFrame(df, geometry=geometry, crs="EPSG:4326")
gdf = gdf.to_crs(epsg=3857)

fig, ax = plt.subplots(figsize=(16, 16))


gdf.plot(ax=ax, color="red", markersize=10)

'''
#load and plot the stops by the stop matching from the bus live data
stops = []
time_based_data = pickle.load(open("Filtered_Data/time_based_data.pkl", "rb"))

for val in time_based_data.values():
  for record in val.values():
    print(record)
    if record[5][0]:
      print('stop found')
      if record[:2] not in stops:
        stops.append(record[:2])


geometry = [Point(xy) for xy in zip(stops[:][0], stops[:][1])]
gdfs = gpd.GeoDataFrame(df, geometry=geometry, crs="EPSG:4326")
gdfs = gdfs.to_crs(epsg=3857)



gdfs.plot(ax=ax, color="-b", markersize=10)
'''

stops_on_routes = pickle.load(open("Filtered_Data/routes_linked_to_stops.pkl.pkl", "rb"))


ax.set_axis_off()
plt.title("Bus Stops")
plt.savefig('bus_stops.png')
plt.show()
