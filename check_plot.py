import numpy as np
import pickle
import matplotlib.pyplot as plt
from pathlib import Path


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


def candle_error_plot(
    distance_time_error,
    n_bins=None,
    bin_size=None,
    svg_path="error_plot.svg",
    png_path="error_plot.png",
    title="Prediction Error",
    stop_distances=None,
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
        for stop_id, stop_distance in stop_distances.items():
            plt.axvline(
                stop_distance / 1000,  # meters -> km
                linestyle=":",
                alpha=0.5,
            )

    plt.axhline(0, linestyle="--")

    plt.xlabel("Distance (km)")

    plt.ylabel("Time error (min)")

    plt.title(title)

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.ylim(0, 5)

    svg_path = Path(svg_path)
    png_path = Path(png_path)
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(svg_path, format="svg", dpi=300, bbox_inches="tight")
    plt.savefig(png_path, format="png", dpi=300, bbox_inches="tight")

    plt.close()

    print(f"Saved: {svg_path}")
    print(f"Saved: {png_path}")


def box_error_plot(
    distance_time_error,
    n_bins=None,
    bin_size=None,
    svg_path="error_boxplot.svg",
    png_path="error_boxplot.png",
    title="Prediction Error",
    stop_distances=None,
    box_width=0.15,
    fig_width_per_box=0.6,
    min_fig_width=14,
    x_margin=0.02,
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

    # scale figure width with the number of boxes so bins don't get
    # crammed together as bin count grows; fig_width_per_box controls
    # how much horizontal room each box gets
    fig_width = max(min_fig_width, len(bin_labels) * fig_width_per_box)
    plt.figure(figsize=(fig_width, 6))

    plt.boxplot(box_data, positions=bin_labels, widths=box_width, showfliers=False)

    if stop_distances is not None:
        for stop_id, stop_distance in stop_distances.items():
            plt.axvline(
                stop_distance / 1000,  # meters -> km
                linestyle=":",
                alpha=0.5,
            )

    plt.axhline(0, linestyle="--")

    # extra breathing room on the left/right edges so the first and
    # last boxes aren't jammed against the axis border
    plt.margins(x=x_margin)

    # boxplot() labels every single position by default with full
    # precision -- when many bins sit close together (e.g. dense area
    # followed by a gap) those labels collide and smear into each other.
    # Reformat to fewer decimals and rotate so they read cleanly.
    ax = plt.gca()
    ax.set_xticks(bin_labels)
    ax.set_xticklabels(
        [f"{v:.2f}" for v in bin_labels], rotation=90, fontsize=8
    )

    plt.xlabel("Distance (km)")
    plt.ylabel("Prediction error (min)")

    plt.title(title)

    plt.grid(True)

    plt.tight_layout()

    svg_path = Path(svg_path)
    png_path = Path(png_path)
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(svg_path, format="svg", dpi=300, bbox_inches="tight")
    plt.savefig(png_path, format="png", dpi=300, bbox_inches="tight")

    plt.close()

    print(f"Saved: {svg_path}")
    print(f"Saved: {png_path}")


# ----------------------------------------------------------------------
# Route-start inspection
# ----------------------------------------------------------------------
# The first bin in a box plot is usually the one worth distrusting most:
# it's where dwell time at the origin terminal, GPS warm-up jitter, and
# RBF edge-extrapolation all pile up together. These two helpers let you
# zoom into just the first N meters without re-running the whole pipeline.


def scatter_error_plot(
    distance_time_error,
    max_distance_m=500,
    svg_path="start_of_route_scatter.svg",
    png_path="start_of_route_scatter.png",
    title="Prediction Error - Start of Route (raw points)",
):
    """
    Plots every individual (distance, error) point under max_distance_m,
    unbinned. Box plots hide which points are driving a wide/skewed box;
    this shows them directly so you can see whether it's a few extreme
    outliers or a genuinely wide, systematic spread.
    """
    data = np.asarray(distance_time_error, dtype=float)
    mask = data[:, 0] <= max_distance_m
    data = data[mask]

    if len(data) == 0:
        print(f"No points under {max_distance_m}m, nothing to plot.")
        return

    distances_km = data[:, 0] / 1000
    errors_min = data[:, 1] / 60

    plt.figure(figsize=(10, 6))
    plt.scatter(distances_km, errors_min, s=10, alpha=0.4)
    plt.axhline(0, linestyle="--", color="C1")
    plt.xlabel("Distance (km)")
    plt.ylabel("Prediction error (min)")
    plt.title(title)
    plt.grid(True)
    plt.tight_layout()

    svg_path = Path(svg_path)
    png_path = Path(png_path)
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(svg_path, format="svg", dpi=300, bbox_inches="tight")
    plt.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {svg_path}")
    print(f"Saved: {png_path}")
    print(f"{len(data)} points under {max_distance_m}m")
    print(f"error range: {errors_min.min():.2f} to {errors_min.max():.2f} min")
    print(f"error median: {np.median(errors_min):.2f} min")


def zoom_box_error_plot(
    distance_time_error,
    max_distance_m=500,
    bin_size=50,
    svg_path="start_of_route_zoom_box.svg",
    png_path="start_of_route_zoom_box.png",
    title="Prediction Error - Start of Route (zoomed)",
):
    """
    Same as box_error_plot but restricted to the first max_distance_m
    meters, with a much finer bin_size so you can see structure that a
    single wide first-bin would otherwise average away.
    """
    data = np.asarray(distance_time_error, dtype=float)
    mask = data[:, 0] <= max_distance_m
    data = data[mask]

    if len(data) == 0:
        print(f"No points under {max_distance_m}m, nothing to plot.")
        return

    box_error_plot(
        data,
        bin_size=bin_size,
        svg_path=svg_path,
        png_path=png_path,
        title=title,
    )


DIRECTORIES = [
    #"results/Time_trips",
    "results/Time"
]
# Set exactly one of these. n_bins -> population-based bins.
# bin_size (meters) -> fixed-width bins, e.g. 250.
N_BINS = None
BIN_SIZE = 250


def process_directory(directory, n_bins=None, bin_size=None, stop_distances=None):
    directory = Path(directory)

    if not directory.exists():
        print(f"Skipping missing directory: {directory}")
        return

    svg_dir = directory / "SVG"
    png_dir = directory / "PNG"
    svg_dir.mkdir(parents=True, exist_ok=True)
    png_dir.mkdir(parents=True, exist_ok=True)

    pickle_files = sorted(directory.glob("*.pickle"))
    if not pickle_files:
        print(f"No .pickle files found in {directory}")
        return

    for pkl_path in pickle_files:
        print(f"Processing {pkl_path}")

        with open(pkl_path, "rb") as f:
            distance_time_error = pickle.load(f)

        if not distance_time_error:
            print(f"  Empty data in {pkl_path.name}, skipping")
            continue

        stem = pkl_path.stem
        title = stem.replace("_", " ").title()

        candle_error_plot(
            distance_time_error,
            n_bins=n_bins,
            bin_size=bin_size,
            svg_path=svg_dir / f"candle_{stem}.svg",
            png_path=png_dir / f"candle_{stem}.png",
            title=f"Candle Error Plot - {title}",
            stop_distances=stop_distances,
        )

        box_error_plot(
            distance_time_error,
            n_bins=n_bins,
            bin_size=bin_size,
            svg_path=svg_dir / f"box_{stem}.svg",
            png_path=png_dir / f"box_{stem}.png",
            title=f"Box Error Plot - {title}",
            stop_distances=stop_distances,
        )


def main():
    for directory in DIRECTORIES:
        process_directory(directory, n_bins=N_BINS, bin_size=BIN_SIZE)


if __name__ == "__main__":
    main()