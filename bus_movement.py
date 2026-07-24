import pickle
from helper_func import stop_ids_with_routes_cross,time_between_bus_stops
from datetime import datetime,timedelta
import matplotlib.pyplot as plt
import matplotlib.animation as animation


trip_id_based_route = pickle.load(open("Filtered_Data/non_interpolated/trip_id_based_route.pkl", "rb"))
route_trips_stops = pickle.load(open("Filtered_Data/non_interpolated/stops_trip_based_route.pkl", "rb"))
bus_stops = pickle.load(open("Filtered_Data/bus_stops.pkl", "rb"))
bus_routes = pickle.load(open("Filtered_Data/bus_routes.pkl", "rb"))
print('routes and stops loaded')
route_based_merged = pickle.load(open("Filtered_Data/interpolated/route_based_merged.pkl","rb"))
print("data loaded")



def animate_bus(bus_data, bus_stops,bus_routes,route_id):

    # sort by time
    bus_data = sorted(bus_data, key=lambda x: x[0])
    route_bus_stops = bus_routes[route_id][1]
    
    lats = [p[1] for p in bus_data]
    lons = [p[2] for p in bus_data]
    
    flags = [p[3] for p in bus_data]
    data_stops_ids = {p[4] for p in bus_data if p[3]}
    print([p[0] for p in bus_data if p[4] == True])
    
    fig, ax = plt.subplots(figsize=(10, 8))
    #not_in_stops = list(stop_ids_with_routes_cross(bus_stops,bus_routes,route_id))
    
    #print("Not in stops:",not_in_stops)
    print(f'Over all stops on the trip {len(data_stops_ids)}')
    print(f'Stops taken {data_stops_ids}')

    stop_lats = [bus_stops[v][0] for v in route_bus_stops]
    stop_lons = [bus_stops[v][1] for v in route_bus_stops]
    
    ax.scatter(
        stop_lons,
        stop_lats,
        color="red",
        s=10,
        marker="x",
        alpha=0.5,
        label="Bus stops",
    )

    (bus_point,) = ax.plot([], [], "o", markersize=5, label="Bus")



    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Bus Movement Animation")
    ax.legend()

    # axis limits
    margin = 0.01
    #ax.set_xlim(34.5, 35.5)
    #ax.set_ylim(33.7, 34.5)

    # data for animation
    x_data, y_data = [], []
    def update(frame):
        x_data.append(lons[frame])
        y_data.append(lats[frame])
        if frame > 0:
            diff = bus_data[frame][0]-bus_data[frame - 1][0]
            if int(diff.total_seconds())<30:
                #print(diff)
                pass
        if bus_data[frame][3]:
            pass
            #print(bus_data[frame][5])
            #color='green'
            
            #print(f'time : {bus_data[frame][0]}')
            #print(f'Bus stop id {bus_data[frame][4]}')
            #time_diff=time_between_bus_stops(bus_data[frame][4],bus_trip_id_data)
            #total_seconds = int(time_diff.total_seconds())

            #hours = total_seconds // 3600
            #minutes = (total_seconds % 3600) // 60
            #seconds = total_seconds % 60

            #print(f"{hours}h {minutes}m {seconds}s")
        else:
            color = 'blue'
        bus_point.set_data([x_data[-1]], [y_data[-1]])
        bus_point.set_color(color=color)

        return bus_point

    ani = animation.FuncAnimation(
        fig,
        update,
        frames=len(bus_data),
        interval=10,  # speed (ms per frame)
    )
    writer = animation.PillowWriter(fps=60, metadata=dict(artist='Me'), bitrate=1800)
    ani.save('non_interpolated_data.gif', writer=writer)
    plt.show()



def plot_time_path(data):
    data = sorted(data, key=lambda x: x[0])

    lats = [d[1] for d in data]
    lons = [d[2] for d in data]

    plt.figure(figsize=(8, 6))
    plt.plot(lons, lats, linewidth=1)

    plt.scatter(lons[0], lats[0], color="green", label="Start")
    plt.scatter(lons[-1], lats[-1], color="red", label="End")

    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.title("Bus Route Path Over Time")
    plt.legend()
    plt.show()

def plot_time_map_with_stops(bus_data, bus_stops):
    # sort by time
    plt.figure(figsize=(10, 8))
    
    #find route's bus stops cords
    route_bus_stops = bus_routes[route_id][1]

    stop_lats = [bus_stops[v][0] for v in route_bus_stops]
    stop_lons = [bus_stops[v][1] for v in route_bus_stops]

    plt.scatter(stop_lons, stop_lats, color="red", s=5, marker="x", label="Bus stops",alpha=0.7)

    bus_data = sorted(bus_data, key=lambda x: x[0])

    # bus movement
    lats = [p[1] for p in bus_data]
    lons = [p[2] for p in bus_data]
    t = list(range(len(bus_data)))
    #points for bus stops


    plt.scatter(lons, lats, c=t, cmap="viridis", s=3, label="Bus path",alpha=1)
    
    plt.colorbar(label="Time progression")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.title("Bus Movement + Stops Over Time Map")
    #plt.xlim(34.9, 35.1)
    #plt.ylim(33.925, 34.1)
    plt.legend()
    plt.savefig('interpolated.png')
    plt.show()


bus_data = []
route_id = 330011  # 330011 380022 430011 460011 50000012
trip_id = list(trip_id_based_route[route_id].keys())[0]
#print(f"trip_id {trip_id}")
bus_trip_id_data = dict(sorted(trip_id_based_route[route_id][trip_id].items()))

# sort by time
print(route_id)

#for trip based hasmap

for key, val in bus_trip_id_data.items():
    if len(val) < 7:
        bus_data.append((key, val[0], val[1], False, -1))
    else:
        bus_data.append((key, val[0], val[1],val[6],val[7],val[6:]))
    
for j in bus_routes[route_id][1]:
    if bus_stops.get(j,False):
        pass
    else:
        print(f'stop id {j} not in bus_stop data')
'''
for key, val in route_based_merged[route_id].items():
    bus_data.append((key, val[0], val[1], val[6], val[7]))
'''
#plot_time_path(bus_data)
#plot_time_map_with_stops(bus_data= bus_data, bus_stops= bus_stops)
animate_bus(bus_data=bus_data,bus_stops=bus_stops,route_id=route_id,bus_routes=bus_routes)
for stop,value in route_trips_stops[route_id][trip_id].items():
    print(f'current stop id : {stop}')
    lis = value[0]
    if len(lis) == 2:
        print(f'current time : {value[0][0][0]}')
    else:
        print(f"current time : {value[0][1][0]}")
    
    print(f'previous stop {value[1][0]}\nnext stop {value[1][1]}')
    print(f'waiting time {value[2][0]}')
    print(f'travel time until next stop {value[3][0]}')
    print(f'distance until next stop {value[3][1]}\n\n')

'''
route_on_data =set()
for i in list(id_based_route.get(route_id).values()):
    for j in list(i.values()):
        if j[0]:
            route_on_data.add(j[2])
        
print(route_on_data,bus_routes[route_id][1],sep = '\n')
'''