import os
import sys
import pickle
import joblib
import random
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import datetime

# ----------------------------------------------------------------------
# WHAT CHANGED VS. THE RBF-CORRECTION SCRIPT
# ----------------------------------------------------------------------
# There is no RBF model anywhere in this script. The LSTM is trained to
# predict, directly, how many seconds it will take to go from an
# "anchor" point (current time, current distance, current velocity,
# weekday, is_weekend) to a "target" point further along the route
# (target distance). That's it -- no baseline curve, no correction/
# residual target.
#
# Kept from the original:
#   - trip cleaning (departure detection, stationary/gap/speed filters)
#   - the past-PAST_WINDOW-points sequence fed into the LSTM (gives it
#     recent motion context instead of a single instantaneous snapshot)
#   - checkpoint resume, sample caching, Optuna HPO, plotting utilities
#
# Target = tgt_t - cur_t (seconds). If you want a predicted clock time,
# add the prediction to `current_time` yourself.
#
# ----------------------------------------------------------------------
# WHAT CHANGED IN *THIS* REVISION -- variable-length history
# ----------------------------------------------------------------------
# Previously, anchors were only created starting at i = PAST_WINDOW - 1,
# i.e. any point within the first PAST_WINDOW points of a trip (~800s
# at PAST_WINDOW=40) was never used as an anchor at all -- meaning the
# model never saw, and never learned to handle, the start of a trip.
# Trip starts are exactly where sparse data is most common and often
# exactly what needs correcting/predicting well.
#
# Now:
#   - Anchors start at i = 0 (the very first post-departure point).
#   - build_past_window() builds a fixed-size (PAST_WINDOW, 3) array
#     but only fills in however many REAL points exist so far (as few
#     as 1), right-padding the rest with zeros, and returns real_len.
#   - LSTMTimePredictor.forward() takes `lengths` and uses
#     pack_padded_sequence, so the LSTM mathematically never processes
#     the padded rows -- the pad values are irrelevant, not just
#     "hopefully small."
#   - Two new static features, history_len and time_since_departure,
#     tell the model explicitly how much real lookback it has and how
#     far into the trip the anchor is, instead of forcing it to infer
#     that indirectly.
#   - compute_scalers() only averages over the REAL rows of each
#     sample's sequence features, not the zero-padding.
#   - Sample cache path bumped to _v2 since the sample tuple format
#     changed (now 4 elements, includes real_len) -- an old cache is
#     structurally incompatible and must be rebuilt.
#   - Old checkpoints (lstm_direct_checkpoint.pt / lstm_direct.pt) are
#     ALSO incompatible (static_feat_dim changed, forward() signature
#     changed) -- delete/rename them before running this version;
#     resume=True only helps once you have a checkpoint from THIS
#     version.
# ----------------------------------------------------------------------
#
# ----------------------------------------------------------------------
# LOCAL-RUN CHANGES (this revision)
# ----------------------------------------------------------------------
# Removed the Google Colab detection/mount block entirely -- there's no
# Colab runtime to detect when running locally, so that branch was dead
# weight (and the old fallback hardcoded a single machine's Windows
# path, which wouldn't work for anyone else).
#
# BASE_DIR now resolves, in order:
#   1. The KIOS_BASE_DIR environment variable, if set.
#   2. Otherwise, the directory this script lives in.
# This means you can either drop this script directly inside your KIOS
# folder (works with zero configuration), or keep it anywhere and point
# KIOS_BASE_DIR at your data folder, e.g.:
#     Windows (PowerShell):  $env:KIOS_BASE_DIR = "C:\path\to\KIOS"
#     Windows (cmd):         set KIOS_BASE_DIR=C:\path\to\KIOS
#     macOS / Linux:         export KIOS_BASE_DIR=/path/to/KIOS
# ----------------------------------------------------------------------

BASE_DIR = os.environ.get("KIOS_BASE_DIR") or os.path.dirname(os.path.abspath(__file__))

if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

from helper_func import time_to_seconds

# Separate output folder from the RBF-correction model so nothing gets
# clobbered / mixed up between the two approaches.
MODEL_OUTPUT_DIR = os.path.join(BASE_DIR, "Filtered_Data", "Curves", "LSTM_Direct")
os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)

RESULTS_DIR = os.path.join(BASE_DIR, "results", "LSTM_Direct")
os.makedirs(RESULTS_DIR, exist_ok=True)

LOG_PATH = os.path.join(RESULTS_DIR, "training_log.txt")

# Same reasoning as the original script: fixed seed so the train/val
# trip split is reproducible across restarts / resumes.
SPLIT_SEED = 42

CHECKPOINT_PATH = os.path.join(MODEL_OUTPUT_DIR, "lstm_direct_checkpoint.pt")
# Bumped to _v2 -- sample tuple format changed (now includes real_len),
# so an old cache would be silently misinterpreted if reused.
SAMPLES_CACHE_PATH = os.path.join(
    MODEL_OUTPUT_DIR, "lstm_direct_samples_cache_v2.joblib"
)

OPTUNA_STORAGE = "sqlite:///" + os.path.join(RESULTS_DIR, "optuna_study.db")
OPTUNA_STUDY_NAME = "lstm_direct_hpo"
BEST_PARAMS_PATH = os.path.join(RESULTS_DIR, "best_hparams.joblib")

BUS_DATA_PATH = os.path.join(
    BASE_DIR,
    "Filtered_Data",
    "non_interpolated",
    "with_distance_trip_id_based_route.pkl",
)


# ----------------------------------------------------------------------
# Persistent logging -- writes every line to a file (not just stdout) so
# progress survives an interrupted run.
# ----------------------------------------------------------------------
_LOG_FILE = None


def init_log(log_path):
    global _LOG_FILE
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    _LOG_FILE = open(log_path, "a", buffering=1)  # line-buffered
    log(f"===== New run started: {datetime.datetime.now().isoformat()} =====")


def log(msg):
    print(msg)
    if _LOG_FILE is not None:
        _LOG_FILE.write(f"[{datetime.datetime.now().isoformat()}] {msg}\n")
        _LOG_FILE.flush()
        os.fsync(_LOG_FILE.fileno())


# ----------------------------------------------------------------------
# Error plots (unchanged utility code) -- now used for a single series:
# the direct model's prediction error, not a baseline-vs-corrected pair.
# ----------------------------------------------------------------------
def compute_bin_edges(distances_m, n_bins=None, bin_size=None):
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
):
    data = np.asarray(distance_time_error, dtype=float)
    distances_m = data[:, 0]
    errors = data[:, 1] / 60  # seconds -> minutes

    edges = compute_bin_edges(distances_m, n_bins=n_bins, bin_size=bin_size)

    bin_centers, maes, rmses, stds = [], [], [], []
    for i in range(len(edges) - 1):
        mask = (distances_m >= edges[i]) & (distances_m <= edges[i + 1])
        if np.sum(mask) == 0:
            continue
        bin_errors = errors[mask]
        bin_centers.append((edges[i] + edges[i + 1]) / 2 / 1000)
        maes.append(np.mean(np.abs(bin_errors)))
        rmses.append(np.sqrt(np.mean(bin_errors**2)))
        stds.append(np.std(bin_errors))

    plt.figure(figsize=(12, 5))
    plt.errorbar(bin_centers, rmses, yerr=stds, fmt="o", capsize=4, label="RMSE ± STD")
    plt.plot(bin_centers, maes, marker="s", linestyle=None, label="MAE")
    plt.axhline(0, linestyle="--")
    plt.xlabel("Distance (km)")
    plt.ylabel("Time error (min)")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    svg_path, png_path = Path(svg_path), Path(png_path)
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
    bin_size=500,
    svg_path="error_boxplot.svg",
    png_path="error_boxplot.png",
    title="Prediction Error",
    box_width=0.15,
    fig_width_per_box=0.6,
    min_fig_width=14,
    x_margin=0.02,
):
    data = np.asarray(distance_time_error, dtype=float)
    distances_m = data[:, 0]
    errors_min = data[:, 1] / 60

    edges = compute_bin_edges(distances_m, n_bins=n_bins, bin_size=bin_size)

    box_data, bin_labels = [], []
    for i in range(len(edges) - 1):
        if n_bins is not None:
            mask = (distances_m >= edges[i]) & (distances_m <= edges[i + 1])
        else:
            mask = (distances_m >= edges[i]) & (distances_m < edges[i + 1])
        if np.sum(mask) == 0:
            continue
        box_data.append(errors_min[mask])
        bin_labels.append((edges[i] + edges[i + 1]) / 2 / 1000)

    fig_width = max(min_fig_width, len(bin_labels) * fig_width_per_box)
    plt.figure(figsize=(fig_width, 6))
    plt.boxplot(box_data, positions=bin_labels, widths=box_width, showfliers=False)
    plt.axhline(0, linestyle="--")
    plt.margins(x=x_margin)

    ax = plt.gca()
    ax.set_xticks(bin_labels)
    ax.set_xticklabels([f"{v:.2f}" for v in bin_labels], rotation=90, fontsize=8)

    plt.xlabel("Distance (km)")
    plt.ylabel("Prediction error (min)")
    plt.title(title)
    plt.grid(True)
    plt.tight_layout()

    svg_path, png_path = Path(svg_path), Path(png_path)
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(svg_path, format="svg", dpi=300, bbox_inches="tight")
    plt.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {svg_path}")
    print(f"Saved: {png_path}")


def evaluate_and_plot(
    model, val_samples, scalers, device, plot_dir, n_bins=None, bin_size=250
):
    """
    Runs the trained model over val_samples and plots prediction error
    (actual_time - predicted_time) binned by TARGET distance. There's
    no baseline to compare against anymore, so this is a single series
    instead of the old rbf_only / lstm_corrected pair.
    """
    model.eval()
    ds = TimePredictionDataset(val_samples, scalers)
    loader = DataLoader(ds, batch_size=512, shuffle=False)

    direct_error = []

    idx = 0
    with torch.no_grad():
        for seq, static, target, length in loader:
            seq, static = seq.to(device), static.to(device)
            pred_norm = model(seq, static, length).cpu().numpy()
            pred_time = pred_norm * scalers["target_std"] + scalers["target_mean"]

            batch_n = pred_time.shape[0]
            for b in range(batch_n):
                _, _, static_feats, real_time_diff = val_samples[idx]
                tgt_d = static_feats[1]  # target distance (meters)

                error = float(real_time_diff) - float(pred_time[b])
                direct_error.append([tgt_d, error])
                idx += 1

    plot_dir = Path(plot_dir)

    pickle_dir = plot_dir / "pickles"
    pickle_dir.mkdir(parents=True, exist_ok=True)
    with open(pickle_dir / "direct_prediction_error.pickle", "wb") as f:
        pickle.dump(direct_error, f)
    log(f"Saved raw evaluation array to {pickle_dir}")

    candle_error_plot(
        direct_error,
        bin_size=bin_size,
        n_bins=n_bins,
        svg_path=plot_dir / "SVG" / "candle_direct.svg",
        png_path=plot_dir / "PNG" / "candle_direct.png",
        title="Direct LSTM Travel-Time Prediction Error",
    )
    box_error_plot(
        direct_error,
        bin_size=bin_size,
        n_bins=n_bins,
        svg_path=plot_dir / "SVG" / "box_direct.svg",
        png_path=plot_dir / "PNG" / "box_direct.png",
        title="Direct LSTM Travel-Time Prediction Error",
    )


# ----------------------------------------------------------------------
# Trip cleaning -- identical to the RBF-correction script so the two
# approaches see the same notion of "trip start" and the same cleaned
# points. Unrelated to RBF; it's just data hygiene.
# ----------------------------------------------------------------------
# PAST_WINDOW is now a CAP on how much history a sample can use, not a
# hard requirement -- see build_past_window()/build_samples() below.
PAST_WINDOW = 40

DEPARTURE_DISTANCE_THRESHOLD = 30  # meters
DEPARTURE_PERSISTENCE = 3
MAX_STATIONARY_TIME = 300
DISTANCE_THRESHOLD = 5
MAX_TIME_GAP = 900
MAX_SPEED = 90


def find_departure_reference(sorted_items):
    run_start_idx = None
    consecutive = 0

    for idx, (point_time, record) in enumerate(sorted_items):
        if record[2] > DEPARTURE_DISTANCE_THRESHOLD:
            if consecutive == 0:
                run_start_idx = idx
            consecutive += 1
            if consecutive >= DEPARTURE_PERSISTENCE:
                return run_start_idx
        else:
            consecutive = 0
            run_start_idx = None

    return None


def build_trip_sequence(trip_dict):
    """
    trip_dict: {datetime: [lat, lon, distance, velocity, ...]}
    Returns a list of (time_seconds, distance, velocity, weekday, is_weekend)
    sorted by time, trimmed to actual departure, with stationary spells /
    large time gaps / speed-implausible jumps removed.
    """
    sorted_items = sorted(trip_dict.items(), key=lambda kv: kv[0])

    departure_idx = find_departure_reference(sorted_items)
    if departure_idx is None:
        return []

    sorted_items = sorted_items[departure_idx:]

    raw_seq = []
    for key, item in sorted_items:
        t_seconds = time_to_seconds(key.time())
        distance = item[2]
        velocity = item[3]
        weekday = key.weekday()
        is_weekend = 1.0 if weekday >= 5 else 0.0
        raw_seq.append((t_seconds, distance, velocity, weekday, is_weekend))

    stationary_filtered = []
    stationary_start = None
    last_distance = None
    for point in raw_seq:
        t_seconds, distance = point[0], point[1]
        if last_distance is not None:
            distance_change = abs(distance - last_distance)
            if distance_change < DISTANCE_THRESHOLD:
                if stationary_start is None:
                    stationary_start = t_seconds
                if t_seconds - stationary_start > MAX_STATIONARY_TIME:
                    continue
            else:
                stationary_start = None
        stationary_filtered.append(point)
        last_distance = distance

    gap_filtered = []
    previous_t = None
    for point in stationary_filtered:
        t_seconds = point[0]
        if previous_t is not None and t_seconds - previous_t > MAX_TIME_GAP:
            continue
        gap_filtered.append(point)
        previous_t = t_seconds

    final_seq = []
    prev_d, prev_t = None, None
    for point in gap_filtered:
        t_seconds, distance = point[0], point[1]
        if prev_d is not None and t_seconds != prev_t:
            implied_speed = (distance - prev_d) / (t_seconds - prev_t)
            if implied_speed > MAX_SPEED or implied_speed < -5:
                continue
        final_seq.append(point)
        prev_d, prev_t = distance, t_seconds

    return final_seq


# ----------------------------------------------------------------------
# Variable-length past window -- shared by build_samples() (training)
# and would-be prediction scripts. Builds a fixed-size (PAST_WINDOW, 3)
# array but only fills in the REAL points available so far (as few as
# 1 for an anchor right at trip start); the rest is zero-padding.
# Real data always occupies indices [0:real_len] in chronological
# order ending at the anchor -- this layout is exactly what
# torch.nn.utils.rnn.pack_padded_sequence expects (real rows first,
# padding after), so the LSTM never actually processes the padded rows
# regardless of what value they hold.
# ----------------------------------------------------------------------
def build_past_window(seq, anchor_idx, cur_t, cur_d):
    start = max(0, anchor_idx - PAST_WINDOW + 1)
    past = seq[start : anchor_idx + 1]
    real_len = len(past)

    seq_feats = np.zeros((PAST_WINDOW, 3), dtype=np.float32)
    seq_feats[:real_len] = np.array(
        [[p[0] - cur_t, p[1] - cur_d, p[2]] for p in past], dtype=np.float32
    )
    return seq_feats, real_len


# ----------------------------------------------------------------------
# Dataset construction (no RBF anywhere)
# ----------------------------------------------------------------------
def build_samples(
    bus_data,
    route_id,
    targets_per_point=3,
    max_horizon=30,
    max_samples=None,
):
    """
    Each sample:
        (
            past_sequence_features,   # (PAST_WINDOW, 3), zero-padded: [dt, dd, velocity] relative to anchor
            real_len,                 # how many of those PAST_WINDOW rows are real
            static_features,          # [cur_d, tgt_d, tgt_d-cur_d, cur_v, is_weekend, weekday, cur_t, history_len, time_since_departure]
            real_time_diff            # target: tgt_t - cur_t, in seconds
        )

    No RBF model is used or needed -- the label is the actual elapsed
    time between the anchor point and the target point.

    Anchors now start at i=0 (the first post-departure point) instead
    of i=PAST_WINDOW-1, so trip-start points are no longer excluded
    from training -- they just get a short/empty history window
    (real_len as low as 1). The two new static features (history_len,
    time_since_departure) tell the model explicitly how much real
    lookback it has and how far into the trip it is.
    """
    effective_max_samples = max_samples if max_samples is not None else float("inf")

    samples = []

    stats = {
        "trips_total": 0,
        "trips_no_departure": 0,
        "trips_too_short": 0,
        "anchors_total": 0,
        "future_candidates_total": 0,
        "future_skipped_backward": 0,
        "future_skipped_nonpositive_time": 0,
        "samples_kept": 0,
    }

    trips = bus_data[route_id]

    for trip_dict in tqdm(
        trips.values(),
        desc=f"Building samples (limit {max_samples if max_samples is not None else 'none'})",
    ):
        if len(samples) >= effective_max_samples:
            break

        stats["trips_total"] += 1

        seq = build_trip_sequence(trip_dict)
        if not seq:
            stats["trips_no_departure"] += 1
            continue

        n = len(seq)
        # Only real requirement now: at least one anchor + one future
        # point. PAST_WINDOW no longer gates trip eligibility.
        if n < 2:
            stats["trips_too_short"] += 1
            continue

        departure_t = seq[0][0]

        for i in range(0, n - 1):
            if len(samples) >= effective_max_samples:
                break

            stats["anchors_total"] += 1

            cur_t, cur_d, cur_v, weekday, is_weekend = seq[i]

            seq_feats, real_len = build_past_window(seq, i, cur_t, cur_d)
            time_since_departure = cur_t - departure_t

            future_idxs = list(range(i + 1, min(i + 1 + max_horizon, n)))
            if not future_idxs:
                continue

            chosen = random.sample(
                future_idxs, k=min(targets_per_point, len(future_idxs))
            )

            for j in chosen:
                if len(samples) >= effective_max_samples:
                    break

                stats["future_candidates_total"] += 1

                tgt_t, tgt_d, _, _, _ = seq[j]

                if tgt_d < cur_d:
                    stats["future_skipped_backward"] += 1
                    continue

                real_time_diff = tgt_t - cur_t
                if real_time_diff <= 0:
                    stats["future_skipped_nonpositive_time"] += 1
                    continue

                static_feats = [
                    cur_d,
                    tgt_d,
                    tgt_d - cur_d,
                    cur_v,
                    is_weekend,
                    weekday,
                    cur_t,
                    real_len,
                    time_since_departure,
                ]

                samples.append((seq_feats, real_len, static_feats, real_time_diff))
                stats["samples_kept"] += 1

    print("\n---- build_samples diagnostics ----")
    for k, v in stats.items():
        print(f"{k}: {v}")
    print("-----------------------------------")
    print(f"FINAL SAMPLE COUNT: {len(samples)}")

    return samples


# ----------------------------------------------------------------------
# Normalization
# ----------------------------------------------------------------------
def compute_scalers(samples):
    if len(samples) == 0:
        raise ValueError(
            "compute_scalers received 0 samples -- check build_samples diagnostics above."
        )

    # Only the REAL (non-padded) rows of each sample's history should
    # inform the sequence-feature scaler -- padded zero rows are never
    # fed to the LSTM (pack_padded_sequence skips them), so including
    # them here would just bias the mean/std with fake zeros.
    seq_stack = np.concatenate(
        [s[0][: s[1]] for s in samples], axis=0
    )  # (sum(real_len), 3)
    seq_mean = seq_stack.mean(axis=0)
    seq_std = seq_stack.std(axis=0) + 1e-6

    static_arr = np.array([s[2] for s in samples], dtype=np.float32)
    # static_feats = [cur_d, tgt_d, tgt_d-cur_d, cur_v, is_weekend, weekday, cur_t, history_len, time_since_departure]
    # continuous columns: 0,1,2,3,6,7,8 (skip is_weekend=4, weekday=5)
    cont_idx = [0, 1, 2, 3, 6, 7, 8]
    static_mean = static_arr[:, cont_idx].mean(axis=0)
    static_std = static_arr[:, cont_idx].std(axis=0) + 1e-6

    targets = np.array([s[3] for s in samples], dtype=np.float32)
    target_mean = targets.mean()
    target_std = targets.std() + 1e-6

    return {
        "seq_mean": seq_mean,
        "seq_std": seq_std,
        "cont_idx": cont_idx,
        "static_mean": static_mean,
        "static_std": static_std,
        "target_mean": target_mean,
        "target_std": target_std,
    }


def encode_static(static_feats, scalers):
    cont_idx = scalers["cont_idx"]
    arr = np.array(static_feats, dtype=np.float32)
    cont = (arr[cont_idx] - scalers["static_mean"]) / scalers["static_std"]

    is_weekend = arr[4]
    weekday = int(arr[5])
    weekday_onehot = np.zeros(7, dtype=np.float32)
    weekday_onehot[weekday] = 1.0

    return np.concatenate([cont, [is_weekend], weekday_onehot]).astype(np.float32)


class TimePredictionDataset(Dataset):
    def __init__(self, samples, scalers):
        self.samples = samples
        self.scalers = scalers

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        seq_feats, real_len, static_feats, target = self.samples[idx]
        seq_norm = (seq_feats - self.scalers["seq_mean"]) / self.scalers["seq_std"]
        static_norm = encode_static(static_feats, self.scalers)
        target_norm = (target - self.scalers["target_mean"]) / self.scalers[
            "target_std"
        ]
        return (
            torch.tensor(seq_norm, dtype=torch.float32),
            torch.tensor(static_norm, dtype=torch.float32),
            torch.tensor(target_norm, dtype=torch.float32),
            torch.tensor(real_len, dtype=torch.int64),
        )


# ----------------------------------------------------------------------
# Model (same architecture as before -- forward() now also takes
# `lengths` and packs the sequence so padded rows are never processed)
# ----------------------------------------------------------------------
class LSTMTimePredictor(nn.Module):
    def __init__(
        self,
        seq_feat_dim=3,
        static_feat_dim=15,  # 7 continuous + is_weekend + 7 weekday one-hot
        hidden_size=64,
        num_layers=2,
        dropout=0.2,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            seq_feat_dim,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size + static_feat_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, seq, static, lengths):
        """
        lengths: (batch,) int64 tensor -- how many of each sample's
        PAST_WINDOW rows are real (vs zero-padding), as built by
        build_past_window(). Packing means h_n[-1] ends up as the top
        layer's hidden state right after the last REAL timestep for
        each sequence, regardless of what's in the padded rows after it.
        """
        lengths_cpu = lengths.detach().to("cpu")
        packed = pack_padded_sequence(
            seq, lengths_cpu, batch_first=True, enforce_sorted=False
        )
        _, (h_n, _) = self.lstm(packed)
        last_hidden = h_n[-1]
        x = torch.cat([last_hidden, static], dim=1)
        return self.head(x).squeeze(-1)


# ----------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------
def load_bus_data():
    return pickle.load(open(BUS_DATA_PATH, "rb"))


def get_samples_and_scalers(
    route_id,
    bus_data,
    use_sample_cache=True,
    train_max_trips=200,
    val_max_trips=20,
):
    """
    Same caching strategy as the original script: cache is independent
    of model hyperparameters, keyed on (route_id, SPLIT_SEED,
    train_max_trips, val_max_trips), reused across HPO trials and fresh
    training runs, invalidated automatically if those params change.
    """
    if use_sample_cache and os.path.exists(SAMPLES_CACHE_PATH):
        log(f"Found cached samples at {SAMPLES_CACHE_PATH} -- checking freshness")
        cache = joblib.load(SAMPLES_CACHE_PATH)
        cached_params = cache.get("build_params")
        current_params = {
            "route_id": route_id,
            "split_seed": SPLIT_SEED,
            "train_max_trips": train_max_trips,
            "val_max_trips": val_max_trips,
        }

        if cached_params == current_params:
            train_samples = cache["train_samples"]
            val_samples = cache["val_samples"]
            scalers = cache["scalers"]
            log(
                f"Cache is fresh -- loading. Train samples: {len(train_samples)}  Val samples: {len(val_samples)}"
            )
            return train_samples, val_samples, scalers
        else:
            log(
                "Cache is STALE (build parameters differ from what was requested) "
                f"-- rebuilding.\n  cached:   {cached_params}\n  requested: {current_params}"
            )

    random.seed(SPLIT_SEED)
    trip_keys = list(bus_data[route_id].keys())
    random.shuffle(trip_keys)

    train_keys = trip_keys[:train_max_trips]
    val_keys = trip_keys[train_max_trips : train_max_trips + val_max_trips]

    log(
        f"Using {len(train_keys)} trips for training "
        f"(requested {train_max_trips}) and {len(val_keys)} trips for "
        f"validation (requested {val_max_trips}) out of {len(trip_keys)} total trips."
    )

    train_bus_data = {route_id: {k: bus_data[route_id][k] for k in train_keys}}
    val_bus_data = {route_id: {k: bus_data[route_id][k] for k in val_keys}}

    log("Building training samples...")
    train_samples = build_samples(train_bus_data, route_id)
    log(f"Train samples: {len(train_samples)}")

    log("Building validation samples...")
    val_samples = build_samples(val_bus_data, route_id)
    log(f"Val samples: {len(val_samples)}")

    scalers = compute_scalers(train_samples)

    log(f"Caching samples + scalers to {SAMPLES_CACHE_PATH}")
    joblib.dump(
        {
            "train_samples": train_samples,
            "val_samples": val_samples,
            "scalers": scalers,
            "build_params": {
                "route_id": route_id,
                "split_seed": SPLIT_SEED,
                "train_max_trips": train_max_trips,
                "val_max_trips": val_max_trips,
            },
        },
        SAMPLES_CACHE_PATH,
    )

    return train_samples, val_samples, scalers


def build_model_and_optimizer(
    scalers,
    device,
    hidden_size=64,
    num_layers=2,
    dropout=0.2,
    lr=1e-3,
    weight_decay=0.0,
):
    static_dim = (
        len(scalers["cont_idx"]) + 1 + 7
    )  # continuous + is_weekend + 7 weekday one-hot
    model = LSTMTimePredictor(
        seq_feat_dim=3,
        static_feat_dim=static_dim,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
    )
    return model, optimizer, scheduler


def run_epoch_loop(
    model,
    optimizer,
    scheduler,
    train_loader,
    val_loader,
    train_ds,
    val_ds,
    scalers,
    device,
    epochs,
    patience,
    start_epoch=0,
    best_val_loss=float("inf"),
    patience_counter=0,
    checkpoint_path=None,
    best_model_path=None,
    scalers_save_path=None,
    trial=None,
    verbose=True,
):
    criterion = nn.SmoothL1Loss(beta=1.0)

    for epoch in range(start_epoch, epochs):
        model.train()
        train_loss = 0.0
        iterator = (
            tqdm(train_loader, desc=f"Epoch {epoch + 1} [train]")
            if verbose
            else train_loader
        )
        for seq, static, target, length in iterator:
            seq, static, target = seq.to(device), static.to(device), target.to(device)
            optimizer.zero_grad()
            pred = model(seq, static, length)
            loss = criterion(pred, target)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * seq.size(0)
        train_loss /= len(train_ds)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for seq, static, target, length in val_loader:
                seq, static, target = (
                    seq.to(device),
                    static.to(device),
                    target.to(device),
                )
                pred = model(seq, static, length)
                loss = criterion(pred, target)
                val_loss += loss.item() * seq.size(0)
        val_loss /= len(val_ds)
        scheduler.step(val_loss)
        val_loss_seconds = val_loss * (scalers["target_std"] ** 2)
        if verbose:
            current_lr = optimizer.param_groups[0]["lr"]

            log(
                f"Epoch {epoch + 1:3d} | "
                f"Train={train_loss:.4f} | "
                f"Val={val_loss:.4f} | "
                f"LR={current_lr:.2e} | "
                f"Val(sec²)={val_loss_seconds:.1f}"
            )

        predictions = []
        targets = []

        with torch.no_grad():
            for seq, static, target, length in val_loader:
                seq = seq.to(device)
                static = static.to(device)

                pred = model(seq, static, length)

                predictions.append(pred.cpu())
                targets.append(target)

        predictions = torch.cat(predictions)
        targets = torch.cat(targets)

        log(
            f"Prediction mean={predictions.mean():.3f} "
            f"std={predictions.std():.3f} | "
            f"Target mean={targets.mean():.3f} "
            f"std={targets.std():.3f}"
        )

        improved = val_loss < best_val_loss
        if improved:
            best_val_loss = val_loss
            patience_counter = 0
            if best_model_path is not None:
                torch.save(model.state_dict(), best_model_path)
            if scalers_save_path is not None:
                joblib.dump(scalers, scalers_save_path)
            if verbose:
                log("  -> saved new best model")
        else:
            patience_counter += 1

        if checkpoint_path is not None:
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_loss": best_val_loss,
                    "patience_counter": patience_counter,
                },
                checkpoint_path,
            )

        if trial is not None:
            import optuna

            trial.report(val_loss, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        if patience_counter >= patience:
            if verbose:
                log("Early stopping.")
            break

    return best_val_loss


# ----------------------------------------------------------------------
# Training (full run)
# ----------------------------------------------------------------------
def train(
    route_id=330011,
    epochs=50,
    batch_size=256,
    lr=1.5e-4,
    patience=7,
    resume=True,
    use_sample_cache=True,
    train_max_trips=1500,
    val_max_trips=150,
    hidden_size=256,
    num_layers=2,
    dropout=0.2,
    weight_decay=0.0,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Using device: {device}")

    bus_data = load_bus_data()

    train_samples, val_samples, scalers = get_samples_and_scalers(
        route_id,
        bus_data,
        use_sample_cache=use_sample_cache,
        train_max_trips=train_max_trips,
        val_max_trips=val_max_trips,
    )

    train_ds = TimePredictionDataset(train_samples, scalers)
    val_ds = TimePredictionDataset(val_samples, scalers)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model, optimizer, scheduler = build_model_and_optimizer(
        scalers,
        device,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
        lr=lr,
        weight_decay=weight_decay,
    )

    start_epoch = 0
    best_val_loss = float("inf")
    patience_counter = 0

    if resume and os.path.exists(CHECKPOINT_PATH):
        log(f"Found checkpoint at {CHECKPOINT_PATH} -- resuming training.")
        ckpt = torch.load(CHECKPOINT_PATH, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_val_loss = ckpt["best_val_loss"]
        patience_counter = ckpt["patience_counter"]
        log(
            f"  -> resuming at epoch {start_epoch + 1}/{epochs}, "
            f"best_val_loss={best_val_loss:.4f}, patience_counter={patience_counter}"
        )
        if start_epoch >= epochs:
            log(
                f"  -> checkpoint epoch ({start_epoch}) already reached "
                f"target epochs ({epochs}); nothing to do. Raise `epochs` to keep training further."
            )
    else:
        log("No checkpoint found (or resume=False) -- starting fresh.")

    best_model_path = os.path.join(MODEL_OUTPUT_DIR, "lstm_direct.pt")
    scalers_save_path = os.path.join(MODEL_OUTPUT_DIR, "lstm_direct_scalers.joblib")

    run_epoch_loop(
        model,
        optimizer,
        scheduler,
        train_loader,
        val_loader,
        train_ds,
        val_ds,
        scalers,
        device,
        epochs=epochs,
        patience=patience,
        start_epoch=start_epoch,
        best_val_loss=best_val_loss,
        patience_counter=patience_counter,
        checkpoint_path=CHECKPOINT_PATH,
        best_model_path=best_model_path,
        scalers_save_path=scalers_save_path,
        trial=None,
        verbose=True,
    )

    log("Training complete.")

    log("Loading best checkpoint for evaluation plots...")
    model.load_state_dict(torch.load(best_model_path, map_location=device))

    evaluate_and_plot(model, val_samples, scalers, device, RESULTS_DIR, bin_size=250)
    log(f"Evaluation plots and pickles saved under {RESULTS_DIR}")


# ----------------------------------------------------------------------
# Optuna HPO (same tuning knobs as the original script)
# ----------------------------------------------------------------------
def make_objective(train_ds, val_ds, scalers, device, epochs_per_trial, trial_patience):
    def objective(trial):
        lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
        dropout = trial.suggest_float("dropout", 0.0, 0.5)
        hidden_size = trial.suggest_categorical("hidden_size", [32, 64, 128, 256])
        num_layers = trial.suggest_int("num_layers", 1, 3)
        batch_size = trial.suggest_categorical("batch_size", [128, 256, 512])

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

        model, optimizer, scheduler = build_model_and_optimizer(
            scalers,
            device,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            lr=lr,
            weight_decay=weight_decay,
        )

        best_val_loss = run_epoch_loop(
            model,
            optimizer,
            scheduler,
            train_loader,
            val_loader,
            train_ds,
            val_ds,
            scalers,
            device,
            epochs=epochs_per_trial,
            patience=trial_patience,
            checkpoint_path=None,
            best_model_path=None,
            scalers_save_path=None,
            trial=trial,
            verbose=False,
        )

        return best_val_loss

    return objective


def run_hpo(
    route_id=330011,
    n_trials=30,
    epochs_per_trial=15,
    trial_patience=4,
    train_best_after=True,
    final_epochs=50,
    final_patience=7,
    train_max_trips=200,
    val_max_trips=20,
):
    try:
        import optuna
    except ImportError:
        log("optuna not found -- installing (pip install optuna)...")
        import subprocess

        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "optuna"], check=True
        )
        import optuna
    from optuna.pruners import MedianPruner

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"[HPO] Using device: {device}")

    bus_data = load_bus_data()
    train_samples, val_samples, scalers = get_samples_and_scalers(
        route_id,
        bus_data,
        use_sample_cache=True,
        train_max_trips=train_max_trips,
        val_max_trips=val_max_trips,
    )
    train_ds = TimePredictionDataset(train_samples, scalers)
    val_ds = TimePredictionDataset(val_samples, scalers)

    objective = make_objective(
        train_ds, val_ds, scalers, device, epochs_per_trial, trial_patience
    )

    study = optuna.create_study(
        study_name=OPTUNA_STUDY_NAME,
        storage=OPTUNA_STORAGE,
        direction="minimize",
        pruner=MedianPruner(n_warmup_steps=3),
        load_if_exists=True,
    )

    log(
        f"[HPO] Starting search: {n_trials} trials, up to {epochs_per_trial} epochs each"
    )
    study.optimize(objective, n_trials=n_trials)

    log(f"[HPO] Best val_loss: {study.best_value:.4f}")
    log(f"[HPO] Best params: {study.best_params}")

    joblib.dump(study.best_params, BEST_PARAMS_PATH)
    log(f"[HPO] Saved best hyperparameters to {BEST_PARAMS_PATH}")

    if train_best_after:
        log("[HPO] Training final full model with best hyperparameters...")
        best = study.best_params
        train(
            route_id=route_id,
            epochs=final_epochs,
            batch_size=best["batch_size"],
            lr=best["lr"],
            patience=final_patience,
            resume=False,
            use_sample_cache=True,
            train_max_trips=train_max_trips,
            val_max_trips=val_max_trips,
            hidden_size=best["hidden_size"],
            num_layers=best["num_layers"],
            dropout=best["dropout"],
            weight_decay=best["weight_decay"],
        )

    return study


if __name__ == "__main__":
    init_log(LOG_PATH)
    train(resume=True, lr=5e-4)
