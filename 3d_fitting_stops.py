import pickle
from helper_func import stop_ids_with_routes_cross, time_between_bus_stops, haversine, time_to_seconds
from datetime import datetime, timedelta, time
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.ndimage import gaussian_filter
from scipy.interpolate import RBFInterpolator
from statsmodels.nonparametric.smoothers_lowess import lowess
from scipy.signal import find_peaks
from scipy.interpolate import SmoothBivariateSpline
import random as rnd
from sklearn.pipeline import make_pipeline
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.linear_model import Ridge
from pysr import PySRRegressor
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist
import joblib
from collections import defaultdict

def gaussian(points):
    t_vals = points[:, 0]  # time in seconds
    d_vals = points[:, 1]  # distance to stop (km)
    v_vals = points[:, 2]  # velocity (m/s)

    d_upper = np.percentile(np.abs(d_vals), 99)

    # Time limits
    t_lower = np.percentile(t_vals, 1)
    t_upper = np.percentile(t_vals, 99)

    mask = (np.abs(d_vals) <= d_upper) & (t_vals >= t_lower) & (t_vals <= t_upper)

    t_vals = t_vals[mask]
    d_vals = d_vals[mask]
    v_vals = v_vals[mask]
    ##########################################################################
    # Your data
    ##########################################################################

    X = np.column_stack((t_vals, d_vals))
    z = v_vals

    ##########################################################################
    # Build Gaussian Process model
    ##########################################################################
    # Per-dimension length_scale_bounds: [time_bounds, distance_bounds]
    # Time gets a much wider upper bound since it wants to be ~flat (>1000).
    # Distance keeps a tighter range since real local structure exists there.
    kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(
        length_scale=[10.0, 0.1], length_scale_bounds=[(1e-2, 1e5), (1e-2, 1e3)]
    ) + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-6, 1e2))

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "gp",
                GaussianProcessRegressor(
                    kernel=kernel,
                    normalize_y=True,
                    n_restarts_optimizer=10,
                    random_state=42,
                ),
            ),
        ]
    )

    ##########################################################################
    # Train
    ##########################################################################

    model.fit(X, z)

    ##########################################################################
    # Print learned kernel
    ##########################################################################

    print(model.named_steps["gp"].kernel_)

    ##########################################################################
    # Create prediction grid
    ##########################################################################

    x_grid = np.linspace(X[:, 0].min(), X[:, 0].max(), 120)
    y_grid = np.linspace(X[:, 1].min(), X[:, 1].max(), 120)

    Xg, Yg = np.meshgrid(x_grid, y_grid)

    grid = np.column_stack((Xg.ravel(), Yg.ravel()))

    ##########################################################################
    # Predict surface (+ uncertainty, since that's the GP's real advantage)
    ##########################################################################

    Z, Z_std = model.predict(grid, return_std=True)
    Z = Z.reshape(Xg.shape)
    Z_std = Z_std.reshape(Xg.shape)

    ##########################################################################
    # Plot mean surface
    ##########################################################################

    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(111, projection="3d")

    ax.plot_surface(Xg, Yg, Z, cmap="viridis", alpha=0.7, linewidth=0)

    ax.scatter(X[:, 0], X[:, 1], z, color="red", s=18)

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Distance to stop (km)")
    ax.set_zlabel("Velocity (km/h)")
    ax.set_title("GP mean surface")

    plt.tight_layout()
    plt.savefig("plot3d_gaussian.svg", dpi=300, bbox_inches="tight")
    plt.show()

    ##########################################################################
    # Plot uncertainty surface (where the GP is making things up)
    ##########################################################################

    fig2 = plt.figure(figsize=(11, 8))
    ax2 = fig2.add_subplot(111, projection="3d")

    ax2.plot_surface(Xg, Yg, Z_std, cmap="magma", alpha=0.85, linewidth=0)

    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Distance to stop (km)")
    ax2.set_zlabel("Predictive std (m/s)")
    ax2.set_title("GP uncertainty surface")
    plt.savefig("plot3d_gaussian_stds.png", dpi=300, bbox_inches="tight")

    plt.tight_layout()
    plt.show()

    return model, (Xg, Yg, Z, Z_std)

def rbf(points, smoothing, stop_id, plotting = True, tittle_text = ''):
    print("Proceeding to RBF analysis")

    # ------------------------------------------------------------
    # Extract data
    # ------------------------------------------------------------
    t_vals = points[:, 0]  # time in seconds
    d_vals = points[:, 1]  # distance km
    v_vals = points[:, 2]  # velocity m/s

    # ------------------------------------------------------------
    # Filter outliers
    # ------------------------------------------------------------
    d_upper = np.percentile(np.abs(d_vals), 99)

    t_lower = np.percentile(t_vals, 1)
    t_upper = np.percentile(t_vals, 99)

    mask = (np.abs(d_vals) <= d_upper) & (t_vals >= t_lower) & (t_vals <= t_upper)

    t_vals = t_vals[mask]
    d_vals = d_vals[mask]
    v_vals = v_vals[mask]

    # ------------------------------------------------------------
    # Normalize inputs
    # ------------------------------------------------------------
    t_mean = t_vals.mean()
    t_std = t_vals.std()

    d_mean = d_vals.mean()
    d_std = d_vals.std()

    t_norm = (t_vals - t_mean) / t_std
    d_norm = (d_vals - d_mean) / d_std

    X = np.column_stack((t_norm, d_norm))

    print(stop_id)
    print(X.shape)
    print(np.unique(X[:,0]).shape)
    print(np.unique(X[:,1]).shape)
        # ------------------------------------------------------------
    # Fit full RBF (all points are centers)
    # ------------------------------------------------------------
    kernel = "multiquadric"

    model = RBFInterpolator(
        X, v_vals, kernel=kernel, neighbors=100, epsilon=1.0, smoothing=smoothing)
    if plotting:
        # ------------------------------------------------------------
        # Plot surface
        # ------------------------------------------------------------
        t_grid = np.linspace(t_norm.min(), t_norm.max(), 200)

        d_grid = np.linspace(d_norm.min(), d_norm.max(), 200)

        TT, DD = np.meshgrid(t_grid, d_grid)

        grid = np.column_stack((TT.ravel(), DD.ravel()))

        v_pred = model(grid).reshape(TT.shape)

        v_pred = gaussian_filter(np.clip(v_pred, 0, None), sigma=1)

        # convert axes back
        T_orig = TT * t_std + t_mean
        D_orig = DD * d_std + d_mean

        fig = plt.figure(figsize=(13, 7))

        ax = fig.add_subplot(111, projection="3d")

        ax.plot_surface(T_orig, D_orig, v_pred, cmap="viridis", alpha=0.75)

        #ax.scatter(t_vals, d_vals, v_vals, color="red", s=4, label="Raw data")

        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Distance to stop (km)")
        ax.set_zlabel("Velocity (m/s)")

        ax.set_title(f"Stop {stop_id} — Velocity surface")

        plt.tight_layout()

        plt.savefig(f"Filtered_Data/Curves/plot3d_rbf_{tittle_text}_{stop_id}.svg", dpi=300, bbox_inches="tight")
        
        #plt.show()
        plt.close(fig)

    # ------------------------------------------------------------
    # Return everything needed to rebuild later
    # ------------------------------------------------------------
    return {
        "model": model,
        "t_mean": t_mean,
        "t_std": t_std,
        "d_mean": d_mean,
        "d_std": d_std,
        "validation": True,
    }

def prepare_route(route_points, stop_lat, stop_lon):
    route_points = np.array(route_points)

    # cumulative distances
    route_cum = np.zeros(len(route_points))

    for i in range(1, len(route_points)):
        route_cum[i] = route_cum[i - 1] + haversine(
            route_points[i - 1][0],
            route_points[i - 1][1],
            route_points[i][0],
            route_points[i][1],
        )

    # find stop index
    stop_idx = np.argmin(
        [haversine(p[0], p[1], stop_lat, stop_lon) for p in route_points]
    )

    stop_s = route_cum[stop_idx]

    return {"route_points": route_points, "route_cum": route_cum, "stop_s": stop_s}

def signed_distance_from_stop_fast(bus_lat, bus_lon, route_info):

    route_points = route_info["route_points"]
    route_cum = route_info["route_cum"]
    stop_s = route_info["stop_s"]

    bus = np.array([bus_lat, bus_lon])

    best_s = 0.0
    best_d = float("inf")

    for i in range(len(route_points) - 1):
        a = route_points[i]
        b = route_points[i + 1]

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

    return best_s - stop_s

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

def fit_explicit_rbf(t_vals, d_vals, v_vals, smoothing=1.0):
    t_vals = np.asarray(t_vals, dtype=float)
    d_vals = np.asarray(d_vals, dtype=float)
    v_vals = np.asarray(v_vals, dtype=float)

    t_mean, t_std = t_vals.mean(), t_vals.std()
    d_mean, d_std = d_vals.mean(), d_vals.std()
    t_n = (t_vals - t_mean) / t_std
    d_n = (d_vals - d_mean) / d_std

    pts = np.column_stack([t_n, d_n])
    N = len(pts)

    # pairwise distances -> thin-plate-spline kernel matrix
    diff = pts[:, None, :] - pts[None, :, :]
    R = np.sqrt((diff**2).sum(-1))
    with np.errstate(divide="ignore", invalid="ignore"):
        Phi = np.where(R > 0, R**2 * np.log(R), 0.0)

    # polynomial tail [1, t, d]
    P = np.column_stack([np.ones(N), t_n, d_n])

    # build the saddle-point system:
    # [Phi+smoothing*I   P ] [w]   [v]
    # [P^T               0 ] [a] = [0]
    A = np.zeros((N + 3, N + 3))
    A[:N, :N] = Phi + smoothing * np.eye(N)
    A[:N, N:] = P
    A[N:, :N] = P.T

    b = np.zeros(N + 3)
    b[:N] = v_vals

    sol = np.linalg.solve(A, b)
    w = sol[:N]
    a0, a1, a2 = sol[N:]

    norm_stats = {"t_mean": t_mean, "t_std": t_std, "d_mean": d_mean, "d_std": d_std}

    def f(t, d):
        """Closed-form velocity surface f(t, d), with t in seconds, d in km."""
        t_n = (t - t_mean) / t_std
        d_n = (d - d_mean) / d_std
        r = np.sqrt((t_n - pts[:, 0]) ** 2 + (d_n - pts[:, 1]) ** 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            phi = np.where(r > 0, r**2 * np.log(r), 0.0)
        return float(np.dot(w, phi) + a0 + a1 * t_n + a2 * d_n)

    return f, w, (a0, a1, a2), pts, norm_stats

def trajectory_reconstruction(
    current_distance,
    current_time,
    current_speed,
    rbf,
    upper_lim,
    lower_lim,
    target_times,
    dt=0.5,
    fade_scale=30.0,
):
    t0, d0, v0 = current_time, current_distance, current_speed
    t, d, v = t0, d0, v0
    targets = [int(x) for x in target_times]
    target_d_v = []
    
    while lower_lim < t < upper_lim:
        d = d + predict_velocity_corrected(t, d,rbf,t0,d0,v0) * dt/1000
        t += dt
        
        if int(t) in targets:
            target_d_v.append([d,v])
    return target_d_v

def gaussian_1d(points):
    d_vals = points[:, 1].reshape(-1, 1)  # distance to stop (km)
    v_vals = points[:, 2]  # velocity (m/s)

    kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(
        length_scale=[0.1], length_scale_bounds=(1e-2, 1e3)
    ) + WhiteKernel(noise_level=0.5, noise_level_bounds=(1e-3, 1e2))

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "gp",
                GaussianProcessRegressor(
                    kernel=kernel,
                    normalize_y=True,
                    n_restarts_optimizer=10,
                    random_state=42,
                ),
            ),
        ]
    )

    model.fit(d_vals, v_vals)
    print(model.named_steps["gp"].kernel_)

    d_grid = np.linspace(d_vals.min(), d_vals.max(), 300).reshape(-1, 1)
    v_pred, v_std = model.predict(d_grid, return_std=True)
    gp = model.named_steps["gp"]
    scaler = model.named_steps["scaler"]

    Z = gp.X_train_
    alpha = gp.alpha_
    kernel = gp.kernel_

    # left side: Constant * RBF
    rbfs = kernel.k1.k2  # <-- THIS is the RBF

    l = rbfs.length_scale
    c = kernel.k1.k1.constant_value
    noise = kernel.k2.noise_level
    mu = scaler.mean_[0]
    sigma = scaler.scale_[0]

    """

    print(kernel)
    print("\nFULL EXPLICIT EQUATION:\n")

    for i in range(len(alpha)):
        print(f"{alpha[i]} * {c} * exp(-(((d - {mu})/{sigma} - {Z[i][0]})**2)/(2*{l}**2))")
    """

    plt.figure(figsize=(9, 5))
    plt.scatter(d_vals, v_vals, color="red", s=12, alpha=0.5, label="Data")
    plt.plot(d_grid, v_pred, color="blue", linewidth=2, label="GP mean")
    """
    plt.fill_between(
        d_grid.ravel(),
        v_pred - 2 * v_std,
        v_pred + 2 * v_std,
        alpha=0.2,
        color="blue",
        label="95% interval",
    )
    """
    plt.xlabel("Distance to stop (km)")
    plt.ylabel("Velocity (m/s)")
    plt.title("GP: velocity vs distance only")
    plt.legend()
    plt.tight_layout()
    plt.savefig("plot2d.svg", dpi=300, bbox_inches="tight")

    plt.show()

    return model


def predict_velocity(time_sec, distance_km, rbf):
    # normalize
    t_norm = (time_sec - t_mean) / t_std
    d_norm = (distance_km - d_mean) / d_std

    # RBF prediction
    return rbf([[t_norm, d_norm]])[0]

def predict_velocity_corrected(t, d, rbf, t0, d0, v0, fade_scale=30.0):
    """
    Blend RBF prediction with a known initial velocity v0.
    The correction (v0 - rbf_estimate_at_start) decays smoothly
    as we move away from the starting point in time.
    """
    rbf_v = predict_velocity(t, d, rbf)

    # How far are we from the known starting point?
    elapsed = abs(t - t0)

    # Discrepancy between observation and RBF surface at t0
    rbf_v0 = predict_velocity(t0, d0, rbf)
    correction = v0 - rbf_v0

    # Exponential decay of correction's influence
    weight = np.exp(-elapsed / fade_scale)

    v_corrected = rbf_v + weight * correction
    return max(v_corrected, 0.0) 

bus_stops = pickle.load(open("Filtered_Data/bus_stops.pkl", "rb"))
trips_stop_data = pickle.load(open("Filtered_Data/non_interpolated/stops_trip_based_route.pkl", "rb"))
routes_info = pickle.load(open("Filtered_Data/bus_routes.pkl", "rb"))
trips_before_stop_data = pickle.load(open("Filtered_Data/non_interpolated/before_stops_trip_based_route.pkl", "rb"))
print('data loaded')

def stop_fitting(bus_stops, routes_info, all_stop_data, routes_stop_distance_info,stop_id = 7832, plotting = True):

    smoothing = 1
    potential_test_points = []
    data_points = []
    random_point = None


    for route_id, trips in all_stop_data.items():
        print(f"now on route id for near stop graphs:{route_id}")
        route_points = routes_info[route_id][0]
        for trip, stops in trips.items():
            target_stop_points = stops[stop_id][0]
            point_time = target_stop_points[1][0].time()
            
            if time(11, 30) < point_time < time(12, 10):
                pass
            #stop_idx = route_points.index(bus_stops[stop_id])
            counter = 0
            three_point = []
            flag = False
            first_point_time = time_to_seconds(target_stop_points[0][0].time())
            if len(target_stop_points) !=3:
                print('ERROR SOMETHING GOING WRONG')
            for idx,target_point in enumerate(target_stop_points):
                point_time = time_to_seconds(target_point[0].time())
                
                #point_time = point_time - first_point_time #relative time from first observation
                
                point_cords = target_point[1][:2]
                point_velocity = target_point[1][-1]
                
                point_stop_distance = signed_distance_from_stop_fast(point_cords[0], point_cords[1], routes_stop_distance_info)
                point_stop_distance *= 1000
                '''
                if point_velocity > 24 and point_velocity < 25.5:
                    v_counter +=1
                if idx == 1 and point_velocity <= 10 and abs(point_stop_distance) < 0.01 :
                    three_point.append([point_time, point_stop_distance, point_velocity])
                    flag = True
                elif idx != 1 and abs(point_stop_distance) < 0.2:
                    three_point.append([point_time, point_stop_distance, point_velocity])
                    counter+=1
                '''
                
                '''
                DO NOT TOUCH THIS IS ONLY FOR DUPLICATE CHECK !!!!!!
                if (idx > 0 and [point_time, point_stop_distance, point_velocity] in three_point) or [point_time, point_stop_distance, point_velocity] in data_points :
                    continue
                '''
                if abs(point_stop_distance) < 150:
                    three_point.append([point_time, point_stop_distance, point_velocity])

            
            
            if len(three_point) > 1 and counter > 1 and not flag:
                potential_test_points.append(three_point)
                counter+=1
            data_points.extend(three_point)
    
    
    
    print('upload of points finished proceeding to fitting methods')
    print(len(potential_test_points))
    print(len(data_points))
    if len(data_points) == 0:
        return { "validation" : False}
    points = np.array(data_points)
    
    # model, (Xg, Yg, Z, Z_std) = gaussian(points)

    # model, predict= symbolic_surface_fit(points)
    # plot_model(points,predict)
    # spline_surface_fit(points, s=len(points)*5 * np.var(points[:, 2]))
    # gaussian(points)
    # model_1d = gaussian_1d(points)
    
    model = rbf(points,smoothing,stop_id, plotting,'at_stop')
    
    '''
    #DUPLICATE CHECK AND YEAH YOU FUCKING NEED THIS !!!
    import pandas as pd

    points = np.array(data_points)

    df = pd.DataFrame(points, columns=["t", "d", "v"])

    # mark duplicates
    dup_mask = df.duplicated(keep=False)

    duplicates = df[dup_mask].sort_values(["t", "d", "v"])

    print("Total duplicated rows:", len(duplicates))
    print(duplicates)


    exit()
    '''
    return model

def before_stop_fitting(bus_stops,routes_info,all_stop_data, routes_stop_distance_info,stop_id = 7832,plotting = True):

    smoothing = 1
    potential_test_points = []
    data_points = []

    for route_id, trips in all_stop_data.items():
        print(f"now on route id for out of stop graphs:{route_id}")
        for trip, stops in trips.items():
            if stops[stop_id] == []:
                continue
            before_stop_points = stops[stop_id]
            #print(before_stop_points)
            point_time = before_stop_points[0][0].time()

            if time(11, 30) < point_time < time(12, 10):
                pass
            # stop_idx = route_points.index(bus_stops[stop_id])
            counter = 0
            three_point = []
            flag = True
            first_point_time = time_to_seconds(before_stop_points[0][0].time())
            
            for idx, target_point in enumerate(before_stop_points):
                point_time = time_to_seconds(target_point[0].time())

                # point_time = point_time - first_point_time #relative time from first observation

                point_cords = target_point[1][:2]
                point_velocity = target_point[1][-1]

                point_stop_distance = signed_distance_from_stop_fast(point_cords[0], point_cords[1], routes_stop_distance_info)
                point_stop_distance *= 1000
                if point_stop_distance < -150:
                    three_point.append([point_time, point_stop_distance, point_velocity])
                else:
                    flag = False
            
            if len(three_point) > 1 and flag:
                potential_test_points.append(three_point)
            
            data_points.extend(three_point)
    
    print("upload of points finished proceeding to fitting methods")
    print(len(potential_test_points))
    print(len(data_points))
    if len(data_points) == 0:
        return {"validation" : False}
    
    points = np.array(data_points)

    # model, (Xg, Yg, Z, Z_std) = gaussian(points)

    # model, predict= symbolic_surface_fit(points)
    # plot_model(points,predict)
    # spline_surface_fit(points, s=len(points)*5 * np.var(points[:, 2]))
    # gaussian(points)
    # model_1d = gaussian_1d(points)

    model = rbf(points, smoothing, stop_id, plotting,'before_stop')
    
    return model


route_id = 330011
stops_in_route = routes_info[route_id][1]

route_stop_graph = defaultdict(dict)
route_before_stop_graph = defaultdict(dict)


for route_stop_id in stops_in_route:
    routes_stop_distance_info = prepare_route(routes_info[route_id][0],bus_stops[route_stop_id][0],bus_stops[route_stop_id][1])
    print('cumulative distance from stop calculated')
    stop_model = stop_fitting(bus_stops,routes_info,trips_stop_data, routes_stop_distance_info,route_stop_id,True)
    before_stop_model = before_stop_fitting(bus_stops, routes_info, trips_before_stop_data, routes_stop_distance_info, route_stop_id, True)
    route_stop_graph[route_id][route_stop_id] = stop_model
    route_before_stop_graph[route_id][route_stop_id] = before_stop_model
    



joblib.dump(route_stop_graph, "Filtered_Data/Curves/route_stop_graph.joblib")
joblib.dump(route_before_stop_graph, "Filtered_Data/Curves/route_before_stop_graph.joblib")