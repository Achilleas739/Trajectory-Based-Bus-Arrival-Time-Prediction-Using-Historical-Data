import re
import numpy as np
import pickle
import matplotlib.pyplot as plt
from pathlib import Path

from prediction import calculate_stop_cumulative_distances


def compute_bin_edges(distances_m, n_bins=None, bin_size=None):
    """
    Build bin edges (in meters) for either binning strategy.

    n_bins is not None -> population-based bins: each bin gets (roughly)
        the same number of samples, edges come from percentiles.
    bin_size is not None -> fixed-width bins of size bin_size meters,
        e.g. 250 -> [0, 250, 500, 750, ...].

    Exactly one of n_bins / bin_size must be provided.
    """
    if (n_bins is None) == (bin_size is None):
        raise ValueError("Set exactly one of n_bins or bin_size, not both/neither.")

    if n_bins is not None:
        edges = np.percentile(distances_m, np.linspace(0, 100, n_bins + 1))
        edges = np.unique(edges)
    else:
        min_d = np.floor(distances_m.min() / bin_size) * bin_size
        max_d = np.ceil(distances_m.max() / bin_size) * bin_size
        edges = np.arange(min_d, max_d + bin_size, bin_size)

    return edges


# ----------------------------------------------------------------------
# Grouped-filename parsing
#
# The evaluation scripts now save results as e.g.
#   route_distance_results_for_next_20_weekday_1530-1830.pickle
#   relative_distance_results_for_next_20_weekend_07-09.pickle
# instead of the old ungrouped
#   route_distance_results_for_next_20.pickle
#
# parse_group_stem() pulls the (metric, foresight, day_type, bucket) out
# of a stem when it matches the grouped convention, and returns None
# otherwise -- so any leftover legacy/ungrouped files (e.g. an old
# Time_trips run) still fall back to the previous plain-stem behavior
# instead of erroring.
# ----------------------------------------------------------------------
_GROUP_STEM_RE = re.compile(
    r"^(relative_distance|route_distance)_results_for_next_(\d+)_(weekday|weekend)_(.+)$"
)

# Cosmetic only: turns a bucket key like "1530-1830" into "15:30-18:30"
# for titles. Falls back to the raw bucket string if it doesn't match
# the "HHMM-HHMM" / "H-H" pattern used by the evaluation scripts.
_BUCKET_LABELS = {
    "07-09": "07:00-09:00",
    "1030-1330": "10:30-13:30",
    "1530-1830": "15:30-18:30",
    "19-21": "19:00-21:00",
}


def parse_group_stem(stem):
    """
    Parse a grouped result filename stem into its components.

    Returns
    -------
    dict with keys "metric" ("route_distance"|"relative_distance"),
    "foresight" (int), "day_type" ("weekday"|"weekend"), "bucket" (str),
    or None if the stem doesn't match the grouped naming convention.
    """
    m = _GROUP_STEM_RE.match(stem)
    if not m:
        return None
    metric, foresight, day_type, bucket = m.groups()
    return {
        "metric": metric,
        "foresight": int(foresight),
        "day_type": day_type,
        "bucket": bucket,
    }


def friendly_title(stem, prefix=""):
    """
    Build a readable plot title from a result filename stem.

    Grouped stems -> "<prefix><Metric> - next <N> pts - <Day> <bucket>"
    Anything else -> falls back to the old "title-cased stem" behavior.
    """
    info = parse_group_stem(stem)
    if info is None:
        return f"{prefix}{stem.replace('_', ' ').title()}"

    metric_label = (
        "Route Distance" if info["metric"] == "route_distance" else "Relative Distance"
    )
    bucket_label = _BUCKET_LABELS.get(info["bucket"], info["bucket"])
    day_label = info["day_type"].title()
    return f"{prefix}{metric_label} - next {info['foresight']} pts - {day_label} {bucket_label}"


def group_subdir_name(stem):
    """
    Returns "<day_type>_<bucket>" for a grouped stem (e.g.
    "weekday_1530-1830"), or None if the stem isn't grouped -- used to
    file comparison plots under a per-group subfolder.
    """
    info = parse_group_stem(stem)
    if info is None:
        return None
    return f"{info['day_type']}_{info['bucket']}"


def candle_error_plot(
    distance_time_error,
    n_bins=None,
    bin_size=None,
    svg_path="error_plot.svg",
    png_path="error_plot.png",
    title="Prediction Error",
    stop_distances=None,
    xlims=None,
):

    data = np.asarray(distance_time_error, dtype=float)

    distances_m = data[:, 0]  # meters
    errors = data[:, 1] / 60  # minutes

    edges = compute_bin_edges(distances_m, n_bins=n_bins, bin_size=bin_size)

    bin_centers = []
    maes = []
    rmses = []
    stds = []

    for i in range(len(edges) - 1):
        mask = (distances_m >= edges[i]) & (distances_m <= edges[i + 1])

        if np.sum(mask) == 0:
            continue

        bin_errors = errors[mask]

        bin_centers.append((edges[i] + edges[i + 1]) / 2 / 1000)  # meters -> km

        maes.append(np.mean(np.abs(bin_errors)))

        rmses.append(np.sqrt(np.mean(bin_errors**2)))

        stds.append(np.std(bin_errors))

    plt.figure(figsize=(12, 5))

    plt.errorbar(bin_centers, rmses, yerr=stds, fmt="o", capsize=4, label="RMSE ± STD")

    plt.plot(bin_centers, maes, marker="s", linestyle=None, label="MAE")

    if stop_distances is not None:
        ax = plt.gca()
        stop_km = [d / 1000 for d in stop_distances.values()]
        ax.plot(
            stop_km,
            [0] * len(stop_km),
            transform=ax.get_xaxis_transform(),  # x in data coords, y in axes coords (0=bottom, 1=top)
            marker="x",
            color="r",
            linestyle="none",
            markersize=8,
            alpha=0.8,
            clip_on=False,
            label="Bus stop",
        )

    plt.axhline(0, linestyle="--")

    plt.xlabel("Distance (km)")

    plt.ylabel("Time error (min)")

    plt.title(title)

    plt.legend()

    if xlims is not None:
        plt.xlim(xlims[0], xlims[1])

    plt.grid(True)

    plt.tight_layout()

    svg_path = Path(svg_path)
    png_path = Path(png_path)
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(svg_path, format="svg", dpi=300, bbox_inches="tight")
    plt.savefig(png_path, format="png", dpi=300, bbox_inches="tight")

    plt.close()

    # print(f"Saved: {svg_path}")
    # print(f"Saved: {png_path}")


def box_error_plot(
    distance_time_error,
    n_bins=None,
    bin_size=None,
    svg_path="error_boxplot.svg",
    png_path="error_boxplot.png",
    title="Prediction Error",
    stop_distances=None,
    ylims=None,
    xlims=None,
):

    data = np.asarray(distance_time_error, dtype=float)

    distances_m = data[:, 0]  # meters
    errors_min = data[:, 1] / 60  # seconds -> minutes

    edges = compute_bin_edges(distances_m, n_bins=n_bins, bin_size=bin_size)

    box_data = []
    bin_labels = []

    for i in range(len(edges) - 1):
        # population bins use inclusive upper edge (percentile edges can
        # repeat boundary values); fixed bins use exclusive upper edge to
        # avoid double-counting a point that lands exactly on a boundary
        if n_bins is not None:
            mask = (distances_m >= edges[i]) & (distances_m <= edges[i + 1])
        else:
            mask = (distances_m >= edges[i]) & (distances_m < edges[i + 1])

        if np.sum(mask) == 0:
            continue

        box_data.append(errors_min[mask])

        bin_labels.append((edges[i] + edges[i + 1]) / 2 / 1000)  # meters -> km

    plt.figure(figsize=(14, 6))

    plt.boxplot(box_data, positions=bin_labels, widths=0.15, showfliers=False)

    if stop_distances is not None:
        ax = plt.gca()
        stop_km = [d / 1000 for d in stop_distances.values()]
        ax.plot(
            stop_km,
            [0] * len(stop_km),
            transform=ax.get_xaxis_transform(),  # x in data coords, y in axes coords (0=bottom, 1=top)
            marker="x",
            color="r",
            linestyle="none",
            markersize=8,
            alpha=0.8,
            clip_on=False,
            label="Bus stop",
        )
        plt.legend()

    plt.xlabel("Distance (km)")
    plt.ylabel("Prediction error (min)")

    plt.title(title)
    if ylims is not None:
        plt.ylim(ylims[0], ylims[1])
    if xlims is not None:
        plt.xlim(xlims[0], xlims[1])
    plt.grid(True)
    plt.tight_layout()

    svg_path = Path(svg_path)
    png_path = Path(png_path)
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(svg_path, format="svg", dpi=300, bbox_inches="tight")
    plt.savefig(png_path, format="png", dpi=300, bbox_inches="tight")

    plt.close()

    # print(f"Saved: {svg_path}")
    # print(f"Saved: {png_path}")


def compare_mae_across_methods(
    directories,
    filename_stem,
    n_bins=None,
    bin_size=None,
    output_dir="results",
    title=None,
    stop_distances=None,
    method_labels=None,
    xlims=None,
):
    """
    Overlay MAE curves for the same pickle file (identified by filename_stem,
    e.g. 'relative_distance_results_for_next_20_weekday_07-09') across
    multiple method directories, so the different prediction methods can
    be compared directly for that exact group.

    method_labels: optional dict mapping a directory's folder name (e.g.
        "Time_trips", "Velocity") to a display label used in the legend
        (e.g. "1D RBF Relative Time Model", "Velocity Model"). If a
        directory's name isn't in the dict, its raw folder name is used
        as a fallback.
    """
    if method_labels is None:
        method_labels = METHOD_LABELS

    plt.figure(figsize=(12, 5))

    found_any = False
    for directory in directories:
        directory = Path(directory)
        pkl_path = directory / f"{filename_stem}.pickle"

        if not pkl_path.exists():
            print(f"  Skipping {directory.name}: {pkl_path.name} not found")
            continue

        with open(pkl_path, "rb") as f:
            distance_time_error = pickle.load(f)

        if not distance_time_error:
            continue

        data = np.asarray(distance_time_error, dtype=float)
        distances_m = data[:, 0]
        errors = data[:, 1] / 60  # minutes

        edges = compute_bin_edges(distances_m, n_bins=n_bins, bin_size=bin_size)

        bin_centers = []
        maes = []

        for i in range(len(edges) - 1):
            mask = (distances_m >= edges[i]) & (distances_m <= edges[i + 1])
            if np.sum(mask) == 0:
                continue
            bin_errors = errors[mask]
            bin_centers.append((edges[i] + edges[i + 1]) / 2 / 1000)  # km
            maes.append(np.mean(np.abs(bin_errors)))

        method_name = method_labels.get(directory.name, directory.name)
        plt.plot(bin_centers, maes, marker="o", label=method_name)
        found_any = True

    if not found_any:
        print(f"  No data found for {filename_stem} in any directory, skipping plot.")
        plt.close()
        return

    if stop_distances is not None:
        ax = plt.gca()
        stop_km = [d / 1000 for d in stop_distances.values()]
        ax.plot(
            stop_km,
            [0] * len(stop_km),
            transform=ax.get_xaxis_transform(),  # x in data coords, y in axes coords (0=bottom, 1=top)
            marker="x",
            color="r",
            linestyle="none",
            markersize=8,
            alpha=0.8,
            clip_on=False,
            label="Bus stop",
        )

    plt.xlabel("Distance (km)")
    plt.ylabel("MAE (min)")
    plt.title(title or friendly_title(filename_stem, prefix="MAE Comparison - "))
    plt.legend()
    plt.ylim(0, 12)
    if xlims is not None:
        plt.xlim(xlims[0], xlims[1])
    plt.grid(True)
    plt.tight_layout()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    svg_path = output_dir / f"all_methods_{filename_stem}.svg"
    png_path = output_dir / f"all_methods_{filename_stem}.png"

    plt.savefig(svg_path, format="svg", dpi=300, bbox_inches="tight")
    plt.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {svg_path}")
    print(f"Saved: {png_path}")


# ----------------------------------------------------------------------
# Batch driver
# ----------------------------------------------------------------------

# Edit these to point at your result directories.
DIRECTORIES = [
    "results/Time",
    "results/Velocity",
    "results/LSTM_Correction",
    "results/LSTM_Direct",
    "results/Time_trips"
]

# Maps a directory's folder name -> the label shown in the comparison
# legend. Edit these to whatever names you want displayed.
METHOD_LABELS = {
    "Time": "2D RBF Relative Time Mode",
    "Velocity": "Velocity Model",
    "LSTM_Correction": "LSTM Correction Model",
    "LSTM_Direct": "LSTM Direct Model",
    "Time_trips" : "Departure time based 1D RBF Relative time"
}

# Set exactly one of these. n_bins -> population-based bins.
# bin_size (meters) -> fixed-width bins, e.g. 250.
N_BINS = None
BIN_SIZE = 250

# Axis limits, set separately per metric type. Use None to leave an axis
# unbounded (matplotlib auto-scales it).
RELATIVE_DISTANCE_XLIM = [0, 5]  # e.g. [0, 5]  (km)
RELATIVE_DISTANCE_YLIM = [-13, 8]  # e.g. [-10, 10]  (min)
ROUTE_DISTANCE_XLIM = None  # e.g. [0, 10]  (km)
ROUTE_DISTANCE_YLIM = [-10, 5]  # (min)

from pathlib import Path
import pickle


def process_directory(
    directory,
    routes_stop_distances,
    relative_n_bins=20,
    route_bin_size=100,
    stop_distances=None,
):
    ylims = None
    xlims = None
    directory = Path(directory)
    stop_distances = None
    if not directory.exists():
        print(f"Skipping missing directory: {directory}")
        return

    svg_dir = directory / "SVG"
    png_dir = directory / "PNG"
    svg_dir.mkdir(parents=True, exist_ok=True)
    png_dir.mkdir(parents=True, exist_ok=True)

    method_name = METHOD_LABELS.get(directory.name, directory.name)

    # Only process the desired pickle files
    pickle_files = sorted(
        [
            p
            for p in directory.glob("*.pickle")
            if p.stem.startswith("relative_distance")
            or p.stem.startswith("route_distance")
        ]
    )

    if not pickle_files:
        print(f"No matching .pickle files found in {directory}")
        return

    for pkl_path in pickle_files:
        print(f"Processing {directory}/{pkl_path.name}")

        with open(pkl_path, "rb") as f:
            distance_time_error = pickle.load(f)

        if not distance_time_error:
            print(f"  Empty data in {pkl_path.name}, skipping")
            continue

        stem = pkl_path.stem

        # Select binning method based on file type
        if stem.startswith("relative_distance"):
            n_bins = None
            bin_size = route_bin_size
            ylims = RELATIVE_DISTANCE_YLIM
            xlims = RELATIVE_DISTANCE_XLIM
            group_info = parse_group_stem(stem)
            if group_info is not None:
                day_label = group_info["day_type"].title()
                bucket_label = _BUCKET_LABELS.get(
                    group_info["bucket"], group_info["bucket"]
                )
                title = (
                    f"Relative Distance - {method_name} - {day_label} {bucket_label}"
                )
                # "Box Error Plot - Relative Distance" is identical across
                # every relative-distance box plot, so drop it there and
                # show only what actually varies (method + day/bucket).
                box_title = f"{method_name} - {day_label} {bucket_label}"
            else:
                title = f"Relative Distance - {method_name}"
                box_title = method_name
        elif stem.startswith("route_distance"):
            n_bins = None
            bin_size = route_bin_size
            stop_distances = routes_stop_distances
            ylims = ROUTE_DISTANCE_YLIM
            xlims = ROUTE_DISTANCE_XLIM
            title = friendly_title(stem)
            box_title = title
        else:
            continue

        candle_error_plot(
            distance_time_error,
            n_bins=n_bins,
            bin_size=bin_size,
            svg_path=svg_dir / f"candle_{stem}.svg",
            png_path=png_dir / f"candle_{stem}.png",
            title=f"Candle Error Plot - {title}",
            stop_distances=stop_distances,
            xlims=xlims,
        )

        box_error_plot(
            distance_time_error,
            n_bins=n_bins,
            bin_size=bin_size,
            svg_path=svg_dir / f"box_{stem}.svg",
            png_path=png_dir / f"box_{stem}.png",
            title=box_title,
            stop_distances=stop_distances,
            ylims=ylims,
            xlims=xlims,
        )


def main():
    routes_info = pickle.load(open("Filtered_Data/bus_routes.pkl", "rb"))
    bus_stops = pickle.load(open("Filtered_Data/bus_stops.pkl", "rb"))
    route_id = 330011
    routes_stop_distance_info = calculate_stop_cumulative_distances(
        routes_info[route_id][0], routes_info[route_id][1], bus_stops
    )

    for directory in DIRECTORIES:
        process_directory(
            directory,
            routes_stop_distance_info,
            relative_n_bins=100,
            route_bin_size=500,
        )

    # Compare MAE across methods for each matching file stem. Since the
    # evaluation scripts now all share the same "_<day_type>_<bucket>"
    # suffix convention, a stem collected here (e.g.
    # "route_distance_results_for_next_20_weekday_07-09") already
    # identifies one specific group, and matches the identically-named
    # file in every other method's directory -- so this naturally
    # produces one comparison plot per group per metric, saved to
    # results/comparison/<day_type>_<bucket>/. Any leftover ungrouped
    # legacy stems (e.g. from an old Time_trips run) fall back to a flat
    # results/comparison/ output, same as before.
    stems = set()
    for directory in DIRECTORIES:
        directory = Path(directory)
        if not directory.exists():
            continue
        for p in directory.glob("*.pickle"):
            if p.stem.startswith("relative_distance") or p.stem.startswith(
                "route_distance"
            ):
                stems.add(p.stem)

    for stem in sorted(stems):
        stop_distances = (
            routes_stop_distance_info if stem.startswith("route_distance") else None
        )

        subdir = group_subdir_name(stem)
        output_dir = f"results/comparison/{subdir}" if subdir else "results/comparison"

        compare_mae_across_methods(
            DIRECTORIES,
            stem,
            bin_size=250,  # matches route_bin_size used above
            output_dir=output_dir,
            stop_distances=stop_distances,
            method_labels=METHOD_LABELS,
        )


if __name__ == "__main__":
    plt.rcParams.update(
        {
            "axes.titlesize": 22,
            "axes.labelsize": 20,
            "xtick.labelsize": 18,
            "ytick.labelsize": 18,
            "legend.fontsize": 18,
        }
    )
    main()
