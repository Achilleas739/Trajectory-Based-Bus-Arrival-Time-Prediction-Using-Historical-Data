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

# ----------------------------------------------------------------------
# Base data directory -- auto-detects Colab (with Drive mounted) vs.
# local Windows so the same script runs in both places unmodified.
# ----------------------------------------------------------------------
try:
    import google.colab  # noqa: F401
    from google.colab import drive

    drive.mount("/content/drive")
    BASE_DIR = "/content/drive/MyDrive/KIOS"
except ImportError:
    BASE_DIR = r"C:\Users\cyach\OneDrive\Desktop\KIOS"

# helper_func.py needs to be importable -- if it's sitting alongside the
# data in BASE_DIR (e.g. uploaded next to Filtered_Data/ on Drive), add
# it to sys.path before importing
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

from helper_func import time_to_seconds

MODEL_OUTPUT_DIR = os.path.join(BASE_DIR, "Filtered_Data", "Curves", "Relative_Time")
os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)

RESULTS_DIR = os.path.join(BASE_DIR, "results", "LSTM_Correction")
os.makedirs(RESULTS_DIR, exist_ok=True)

LOG_PATH = os.path.join(RESULTS_DIR, "training_log.txt")

# Fixed seed for the train/val trip split so that if the script is
# restarted (e.g. after an interrupted run (crash, power loss, Ctrl+C)) and the sample cache is
# missing, rebuilding samples reproduces the SAME split instead of a
# random new one. This matters because a checkpoint's optimizer state
# and epoch count are only meaningful if it keeps training on the same
# train/val data it started on.
SPLIT_SEED = 42

# Where the full resumable training state gets written every epoch
# (weights + optimizer + epoch counter + early-stopping state). This is
# distinct from "lstm_corrector.pt", which only ever holds the single
# best model's weights (used later for evaluation/inference).
CHECKPOINT_PATH = os.path.join(MODEL_OUTPUT_DIR, "lstm_corrector_checkpoint.pt")

# Cache of the (expensive to rebuild) train/val samples + scalers, so a
# resume doesn't have to redo the ~10-15 min build_samples() pass. This
# cache is independent of model hyperparameters and of checkpoint
# resuming -- it only depends on route_id / SPLIT_SEED / the underlying
# data, so it should be reused across HPO trials, fresh training runs,
# and resumed runs alike.
#
# NOTE: the sample tuple format changed (variable-length history +
# history_len/time_since_departure static features) -- any cache built
# by the OLD version of this script is structurally incompatible and
# must be rebuilt. The cache filename below is bumped (v2) specifically
# so an old cache is never silently loaded and misinterpreted.
SAMPLES_CACHE_PATH = os.path.join(
    MODEL_OUTPUT_DIR, "lstm_corrector_samples_cache_v2.joblib"
)

# Where Optuna's study database lives -- SQLite-backed so a HPO run
# that gets interrupted can be resumed with
# study = optuna.load_study(study_name=..., storage=OPTUNA_STORAGE)
# instead of losing all completed trials.
OPTUNA_STORAGE = "sqlite:///" + os.path.join(RESULTS_DIR, "optuna_study.db")
OPTUNA_STUDY_NAME = "lstm_corrector_hpo"
BEST_PARAMS_PATH = os.path.join(RESULTS_DIR, "best_hparams.joblib")


def log(message):
    """
    Prints to stdout as usual AND appends to a log file on disk, so if
    the process gets interrupted mid-run (e.g. machine sleeps while
    locked) you can check how far training got without needing the
    live notebook output. Opened+closed each call (not kept open) so a
    disconnect doesn't lose buffered lines.
    """
    print(message)
    with open(LOG_PATH, "a") as f:
        f.write(message + "\n")


# ----------------------------------------------------------------------
# Must match training of the RBF curve exactly (route_fitting.py /
# rbf()) -- this is now a SINGLE global model per route, not a
# dict-of-30-minute-buckets like the earlier version. It predicts
# relative elapsed time since trip departure directly from
# (absolute time-of-day, distance), rather than distance alone within
# a schedule bucket.
# ----------------------------------------------------------------------
def predict_elapsed_time(rbf_info, current_seconds, distance):
    if not rbf_info["validation"]:
        return None
    model = rbf_info["model"]
    t_norm = (current_seconds - rbf_info["t_mean"]) / rbf_info["t_std"]
    d_norm = (distance - rbf_info["d_mean"]) / rbf_info["d_std"]
    x = np.array([[t_norm, d_norm]])
    t = model(x)[0]
    return max(t, 0.0)


def fix_rbf_platform_dtype(rbf_info):
    """
    scipy's RBFInterpolator stores its internal `powers` array with
    whatever int dtype numpy used when the model was pickled. The
    compiled Pythran evaluation kernel is built expecting int32
    specifically (not "whatever this platform's native int happens to
    be" -- that assumption breaks on some Windows numpy builds where
    np.dtype("int") resolves to int64). So we force powers to int32
    explicitly, once, right after loading, regardless of platform.

    rbf_info is now a single model dict (route_{route_id}_3d_model.joblib),
    not a dict-of-buckets, so this patches just the one model in place.
    """
    model = rbf_info.get("model")
    if model is not None and hasattr(model, "powers"):
        model.powers = np.ascontiguousarray(model.powers, dtype=np.int32)
        print("fix_rbf_platform_dtype: patched 1 model")
    else:
        print("fix_rbf_platform_dtype: no model/powers found -- nothing patched")
    return rbf_info


# ----------------------------------------------------------------------
# Persistent logging -- writes every line to a file on disk (not just
# stdout) so progress survives an interrupted run. Opened in append
# mode and flushed after every write so a killed/crashed session still
# leaves a readable log of how far training got.
# ----------------------------------------------------------------------
import datetime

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
# Candle / box error plots (same flexible-binning versions used in the
# standalone plotting script) -- reused here to evaluate the LSTM
# correction against the raw RBF baseline right after training.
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
    bin_size=None,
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
    Runs the trained model over val_samples and produces candle + box
    plots for two things side by side:
      - "rbf_only": the raw RBF baseline's error (real_time_diff - rbf_time_diff),
        i.e. how wrong the RBF curve alone is with no correction.
      - "lstm_corrected": the residual error after applying the LSTM's
        predicted correction, i.e. how wrong the corrected prediction still is.
    Comparing the two tells you whether the LSTM is actually helping.
    """
    model.eval()
    ds = CorrectionDataset(val_samples, scalers)
    loader = DataLoader(ds, batch_size=512, shuffle=False)

    rbf_only_abs = []
    lstm_corrected_abs = []

    idx = 0
    with torch.no_grad():
        for seq, static, target, length in loader:
            seq, static = seq.to(device), static.to(device)
            pred_norm = model(seq, static, length).cpu().numpy()
            pred_correction = pred_norm * scalers["target_std"] + scalers["target_mean"]

            batch_n = pred_correction.shape[0]
            for b in range(batch_n):
                _, _, static_feats, correction = val_samples[idx]
                tgt_d = static_feats[
                    1
                ]  # absolute distance of the target point (meters)

                rbf_only_abs.append([tgt_d, correction])
                lstm_corrected_abs.append(
                    [tgt_d, correction - float(pred_correction[b])]
                )
                idx += 1

    plot_dir = Path(plot_dir)

    # save the raw arrays, not just the rendered plots -- these are what
    # feed candle_error_plot/box_error_plot, so you can re-bin, re-plot,
    # or run your own analysis later without retraining
    pickle_dir = plot_dir / "pickles"
    pickle_dir.mkdir(parents=True, exist_ok=True)

    with open(pickle_dir / "rbf_only_error.pickle", "wb") as f:
        pickle.dump(rbf_only_abs, f)
    with open(pickle_dir / "lstm_corrected_error.pickle", "wb") as f:
        pickle.dump(lstm_corrected_abs, f)
    log(f"Saved raw evaluation arrays to {pickle_dir}")

    candle_error_plot(
        rbf_only_abs,
        bin_size=bin_size,
        n_bins=n_bins,
        svg_path=plot_dir / "SVG" / "candle_rbf_only.svg",
        png_path=plot_dir / "PNG" / "candle_rbf_only.png",
        title="RBF Baseline Error (no correction)",
    )
    box_error_plot(
        rbf_only_abs,
        bin_size=bin_size,
        n_bins=n_bins,
        svg_path=plot_dir / "SVG" / "box_rbf_only.svg",
        png_path=plot_dir / "PNG" / "box_rbf_only.png",
        title="RBF Baseline Error (no correction)",
    )

    candle_error_plot(
        lstm_corrected_abs,
        bin_size=bin_size,
        n_bins=n_bins,
        svg_path=plot_dir / "SVG" / "candle_lstm_corrected.svg",
        png_path=plot_dir / "PNG" / "candle_lstm_corrected.png",
        title="LSTM-Corrected Error",
    )
    box_error_plot(
        lstm_corrected_abs,
        bin_size=bin_size,
        n_bins=n_bins,
        svg_path=plot_dir / "SVG" / "box_lstm_corrected.svg",
        png_path=plot_dir / "PNG" / "box_lstm_corrected.png",
        title="LSTM-Corrected Error",
    )


# ----------------------------------------------------------------------
# Trip cleaning -- must match the filtering used in route_fitting so the
# LSTM sees the same notion of "trip start" and the same cleaned points
# that the RBF baseline it's correcting was actually trained on.
# ----------------------------------------------------------------------
# PAST_WINDOW is now a CAP on how much history a sample can use, not a
# hard requirement. Anchors near trip start use whatever real history
# is actually available (as little as 1 point) instead of being
# skipped outright -- see build_samples() below. The model is told how
# much real history it got via the "history_len" static feature, and
# the LSTM only ever processes the real (non-padded) steps because
# forward() uses pack_padded_sequence.
PAST_WINDOW = 40

DEPARTURE_DISTANCE_THRESHOLD = 30  # meters -- past this, the bus has left the stop
DEPARTURE_PERSISTENCE = 3  # consecutive points required past the threshold
MAX_STATIONARY_TIME = 300
DISTANCE_THRESHOLD = 5
MAX_TIME_GAP = 900
MAX_SPEED = 90


def find_departure_reference(sorted_items):
    """
    Same persistence-checked departure detection used in route_fitting:
    require several consecutive points past DEPARTURE_DISTANCE_THRESHOLD
    so a single GPS jitter blip while parked doesn't get mistaken for
    departure, then anchor to the START of that run.
    Returns the index into sorted_items of the departure point, or None
    if the bus never sustained movement in this trip's data.
    """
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
    sorted by time, trimmed to start at actual departure (dwell at the
    terminal dropped) and cleaned the same way route_fitting cleans its
    training points: long stationary spells, large GPS time gaps, and
    speed-implausible jumps removed.
    Returns [] if the trip never departs.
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
        weekday = key.weekday()  # 0=Mon ... 6=Sun
        is_weekend = 1.0 if weekday >= 5 else 0.0
        raw_seq.append((t_seconds, distance, velocity, weekday, is_weekend))

    # -------------------------------
    # Remove long stationary periods
    # -------------------------------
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

    # -------------------------------
    # Remove large GPS time gaps
    # -------------------------------
    gap_filtered = []
    previous_t = None

    for point in stationary_filtered:
        t_seconds = point[0]
        if previous_t is not None and t_seconds - previous_t > MAX_TIME_GAP:
            continue
        gap_filtered.append(point)
        previous_t = t_seconds

    # -------------------------------
    # Remove speed-implausible points
    # -------------------------------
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
# Dataset construction
# ----------------------------------------------------------------------
def build_past_window(seq, anchor_idx, cur_t, cur_d):
    """
    Builds the (PAST_WINDOW, 3) padded sequence-feature array for one
    anchor, plus the real (unpadded) length.

    Anchors near trip start simply get fewer real rows (as few as 1,
    the anchor itself) instead of being skipped -- real rows always
    occupy indices [0:real_len] in chronological order ending at the
    anchor, and indices [real_len:PAST_WINDOW] are zero-padding. This
    layout is what torch.nn.utils.rnn.pack_padded_sequence expects
    (real data first, padding after), so the LSTM never actually
    processes the padded rows regardless of what value they hold.
    """
    start = max(0, anchor_idx - PAST_WINDOW + 1)
    past = seq[start : anchor_idx + 1]
    real_len = len(past)

    seq_feats = np.zeros((PAST_WINDOW, 3), dtype=np.float32)
    seq_feats[:real_len] = np.array(
        [[p[0] - cur_t, p[1] - cur_d, p[2]] for p in past], dtype=np.float32
    )
    return seq_feats, real_len


def build_samples(
    bus_data,
    route_id,
    route_model,
    targets_per_point=3,
    max_horizon=30,
    max_samples=None,
):
    """
    Builds LSTM correction samples.

    max_samples=None (default): no cap -- every eligible anchor/target
    pair from every trip in bus_data is turned into a sample. This is
    the expected mode now that trip count itself is capped upstream
    (see train_max_trips/val_max_trips in get_samples_and_scalers), so
    there's no need for a second, indirect sample-count limiter here.
    Pass an integer to stop early once that many samples exist, e.g.
    for a quick smoke test independent of trip count.

    Each sample:
        (
            past_sequence_features,  # (PAST_WINDOW, 3), zero-padded
            real_len,                # how many of those rows are real
            static_features,
            correction
        )

    Anchors now start at i=0 (the very first post-departure point) --
    NOT at PAST_WINDOW-1 like before. Trip-start anchors just get a
    short/empty history window (real_len as low as 1) instead of being
    dropped from training entirely. Two static features
    (history_len, time_since_departure) tell the model explicitly how
    much real context it has and how far into the trip it is, so it
    can learn to rely less on lookback near trip start.

    correction =
        real_time_difference - RBF_predicted_time_difference
    """

    effective_max_samples = max_samples if max_samples is not None else float("inf")

    samples = []

    stats = {
        "trips_total": 0,
        "trips_no_departure": 0,
        "trips_too_short": 0,
        "anchors_total": 0,
        "anchor_elapsed_none": 0,
        "future_candidates_total": 0,
        "future_skipped_backward": 0,
        "future_skipped_no_elapsed": 0,
        "future_skipped_negative_time": 0,
        "samples_kept": 0,
    }

    if not route_model["validation"]:
        print("build_samples: route_model validation failed. No samples created.")
        return samples

    trips = bus_data[route_id]

    for trip_dict in tqdm(
        trips.values(),
        desc=f"Building samples (limit {max_samples if max_samples is not None else 'none'})",
    ):
        # Stop completely once enough samples exist (only relevant if
        # max_samples was explicitly set -- otherwise this never trips)
        if len(samples) >= effective_max_samples:
            break

        stats["trips_total"] += 1

        seq = build_trip_sequence(trip_dict)

        if not seq:
            stats["trips_no_departure"] += 1
            continue

        n = len(seq)

        # Only real requirement now: at least one anchor point plus one
        # future point to predict against. PAST_WINDOW no longer gates
        # trip eligibility -- see build_past_window().
        if n < 2:
            stats["trips_too_short"] += 1
            continue

        departure_t = seq[0][0]

        for i in range(0, n - 1):
            # Stop inside trip as well
            if len(samples) >= effective_max_samples:
                break

            stats["anchors_total"] += 1

            cur_t, cur_d, cur_v, weekday, is_weekend = seq[i]

            elapsed_cur = predict_elapsed_time(route_model, cur_t, cur_d)

            if elapsed_cur is None:
                stats["anchor_elapsed_none"] += 1
                continue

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

                elapsed_tgt = predict_elapsed_time(route_model, tgt_t, tgt_d)

                if elapsed_tgt is None:
                    stats["future_skipped_no_elapsed"] += 1
                    continue

                rbf_time_diff = elapsed_tgt - elapsed_cur

                real_time_diff = tgt_t - cur_t

                if real_time_diff < 0:
                    stats["future_skipped_negative_time"] += 1
                    continue

                correction = real_time_diff - rbf_time_diff

                static_feats = [
                    cur_d,
                    tgt_d,
                    tgt_d - cur_d,
                    is_weekend,
                    weekday,
                    cur_t,
                    rbf_time_diff,
                    real_len,
                    time_since_departure,
                ]

                samples.append((seq_feats, real_len, static_feats, correction))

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
            "compute_scalers received 0 samples -- check the build_samples "
            "diagnostics printed above (likely anchor_elapsed_none eating "
            "everything, meaning route_model['validation'] is False or the "
            "RBF model is otherwise failing to evaluate)."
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
    # continuous static columns: indices 0,1,2,5,6,7,8
    #   0 cur_d, 1 tgt_d, 2 tgt_d-cur_d, 5 cur_t, 6 rbf_time_diff,
    #   7 history_len (real_len), 8 time_since_departure
    # (skip 3 is_weekend, 4 weekday -- handled separately as
    # binary/one-hot in encode_static)
    cont_idx = [0, 1, 2, 5, 6, 7, 8]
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

    is_weekend = arr[3]
    weekday = int(arr[4])
    weekday_onehot = np.zeros(7, dtype=np.float32)
    weekday_onehot[weekday] = 1.0

    return np.concatenate([cont, [is_weekend], weekday_onehot]).astype(np.float32)


class CorrectionDataset(Dataset):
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
# Model
# ----------------------------------------------------------------------
class LSTMCorrector(nn.Module):
    def __init__(
        self,
        seq_feat_dim=3,
        static_feat_dim=15,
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
            nn.Linear(hidden_size + static_feat_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 16),  # <- added hidden layer; repeat this
            nn.ReLU(),  #    Linear -> ReLU -> (optional Dropout)
            nn.Linear(16, 1),  #    pattern to add more, just keep the
        )  #    final Linear's out_features at 1

    def forward(self, seq, static, lengths):
        """
        lengths: (batch,) int64 tensor -- how many of each sample's
        PAST_WINDOW rows are real (vs zero-padding), as built by
        build_past_window(). Packing means the LSTM only ever
        processes the real rows: h_n[-1] ends up as the top layer's
        hidden state right after the last REAL timestep for each
        sequence, regardless of what garbage (if any) sits in the
        padded rows after it.
        """
        # pack_padded_sequence wants lengths on CPU
        lengths_cpu = lengths.detach().to("cpu")
        packed = pack_padded_sequence(
            seq, lengths_cpu, batch_first=True, enforce_sorted=False
        )
        _, (h_n, _) = self.lstm(packed)
        last_hidden = h_n[-1]  # top layer's final hidden state, (batch, hidden_size)
        x = torch.cat([last_hidden, static], dim=1)
        return self.head(x).squeeze(-1)


# ----------------------------------------------------------------------
# Data loading (factored out of train() so both the normal training
# entrypoint and the HPO objective can share it -- this is the
# expensive ~10-15 min part and we do NOT want Optuna trials repeating
# it 30+ times).
# ----------------------------------------------------------------------
def load_route_data(route_id):
    bus_data = pickle.load(
        open(
            os.path.join(
                BASE_DIR,
                "Filtered_Data",
                "non_interpolated",
                "with_distance_trip_id_based_route.pkl",
            ),
            "rb",
        )
    )
    # Single global (time, distance) -> elapsed_time model per route, as
    # produced by route_fitting.py's rbf() -- not a dict keyed by
    # 30-minute schedule bucket like the earlier version.
    route_model = joblib.load(
        os.path.join(MODEL_OUTPUT_DIR, f"route_{route_id}_3d_model.joblib")
    )
    route_model = fix_rbf_platform_dtype(route_model)
    return bus_data, route_model


def get_samples_and_scalers(
    route_id,
    bus_data,
    route_model,
    use_sample_cache=True,
    train_max_trips=1000,
    val_max_trips=100,
):
    """
    Reuse SAMPLES_CACHE_PATH if present and use_sample_cache=True,
    otherwise rebuild the train/val split + samples + scalers from
    scratch and cache them.

    This is intentionally independent from checkpoint resuming
    (train()'s `resume` argument) -- the samples/scalers don't depend
    on model hyperparameters at all, so a fresh training run (new
    hyperparameters, resume=False) or a new HPO trial batch should
    still reuse the same expensive-to-build samples rather than
    rebuilding them every time.

    train_max_trips / val_max_trips: caps on how many TRIPS (not
    samples) go into each split. This is what actually controls how
    long the build takes, since build_samples() iterates trip-by-trip
    -- capping trip count directly is more predictable than capping
    sample count, and gives you a simple, interpretable knob (e.g.
    "just use 200 trips") instead of an indirect sample-count proxy.
    Trips are shuffled (seeded by SPLIT_SEED) then sliced: the first
    train_max_trips go to training, the next val_max_trips go to
    validation, so train/val never overlap even as these caps change.
    build_samples() is called with no max_samples cap here (defaults to
    unlimited) since trip count is now the only limiter -- every
    eligible sample from the selected trips is kept.

    The cache file stores its build parameters (route_id, SPLIT_SEED,
    train_max_trips, val_max_trips) alongside the samples. If a cached
    file exists but was built with DIFFERENT parameters than what's
    being requested now, it's treated as stale and automatically
    rebuilt -- so switching route_id or changing the trip caps no
    longer silently loads mismatched old data; it just rebuilds once
    and re-caches under the new parameters.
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

    # max_samples left unset (None = unlimited) -- trip count above is
    # now the only limiter; every eligible sample from those trips is kept.
    log("Building training samples...")
    train_samples = build_samples(train_bus_data, route_id, route_model)
    log(f"Train samples: {len(train_samples)}")

    log("Building validation samples...")
    val_samples = build_samples(val_bus_data, route_id, route_model)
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
    model = LSTMCorrector(
        seq_feat_dim=3,
        static_feat_dim=static_dim,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    return model, optimizer


def run_epoch_loop(
    model,
    optimizer,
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
    """
    The core train/val epoch loop, shared by both the normal full
    training run (train()) and Optuna trials (objective()). Behavior
    toggles based on which optional paths/trial are passed in:
      - checkpoint_path / best_model_path / scalers_save_path: only
        used for the "real" run -- HPO trials pass None for all three
        so trials don't clobber your actual checkpoint or best model.
      - trial: if an Optuna trial object is passed, reports val_loss
        after every epoch and raises optuna.TrialPruned() if the trial
        looks unpromising compared to other trials (median pruning),
        so bad hyperparameter combos get killed early instead of
        wasting the full epoch budget.
    Returns best_val_loss reached during this call.
    """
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

        val_loss_seconds = val_loss * (scalers["target_std"] ** 2)
        if verbose:
            log(
                f"Epoch {epoch + 1}: train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
                f"val_loss(~sec^2 scale)={val_loss_seconds:.1f}"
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

        # Optuna pruning: report this trial's progress and let the
        # pruner decide (based on how OTHER trials were doing at the
        # same epoch) whether this combo is worth continuing.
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
# Training (full run -- unchanged behavior: resume/checkpoint/best
# model saving/eval plots, just now built from the shared helpers
# above instead of doing everything inline).
# ----------------------------------------------------------------------
def train(
    route_id=330011,
    epochs=50,
    batch_size=256,
    lr=4e-3,
    patience=7,
    resume=True,
    use_sample_cache=True,
    train_max_trips=1000,
    val_max_trips=100,
    hidden_size=256,
    num_layers=2,
    dropout=0.1,
    weight_decay=0.0,
):
    """
    resume=True (default): if a checkpoint from a previous run exists at
    CHECKPOINT_PATH, load model+optimizer+epoch state from it and keep
    training from where it left off, instead of starting over. If no
    checkpoint exists yet, this just behaves like a normal fresh run.
    Set resume=False to force a fresh run and ignore/overwrite any
    existing checkpoint.

    IMPORTANT: any checkpoint saved by the OLD (pre-variable-length-
    history) version of this script is structurally incompatible --
    the static feature vector is now 2 elements longer (history_len,
    time_since_departure) and the model's forward() signature changed
    (adds `lengths`). Loading an old checkpoint's state_dict into the
    new LSTMCorrector will fail (or worse, silently mismatch shapes).
    Delete/rename CHECKPOINT_PATH and SAMPLES_CACHE_PATH's OLD sibling
    before running this version fresh; resume=True only helps once
    you have a checkpoint produced by this version.

    use_sample_cache=True (default): reuse the cached train/val samples
    + scalers from SAMPLES_CACHE_PATH if present, instead of rebuilding
    them. This is independent of `resume` -- the samples don't depend
    on model hyperparameters, so a fresh training run with new
    hyperparameters (resume=False) can and should still reuse the same
    cached samples. Set to False to force a rebuild (e.g. after
    changing route_id, the underlying data, or the trip caps below).

    train_max_trips / val_max_trips: caps passed through to
    get_samples_and_scalers() when the cache needs to be (re)built --
    how many trips (not samples) to draw each split from. Only take
    effect on a cache miss/rebuild -- ignored if a cached file is
    loaded instead.

    hidden_size/num_layers/dropout/weight_decay: exposed so run_hpo()
    can call train() with the best hyperparameters found by Optuna for
    the final full training run. Defaults match the original values.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Using device: {device}")

    bus_data, route_model = load_route_data(route_id)

    train_samples, val_samples, scalers = get_samples_and_scalers(
        route_id,
        bus_data,
        route_model,
        use_sample_cache=use_sample_cache,
        train_max_trips=train_max_trips,
        val_max_trips=val_max_trips,
    )

    train_ds = CorrectionDataset(train_samples, scalers)
    val_ds = CorrectionDataset(val_samples, scalers)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model, optimizer = build_model_and_optimizer(
        scalers,
        device,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
        lr=lr,
        weight_decay=weight_decay,
    )

    # ------------------------------------------------------------------
    # Resume from checkpoint if available. This restores the model AND
    # optimizer weights (so Adam's momentum/variance estimates aren't
    # reset), plus the epoch counter and early-stopping bookkeeping, so
    # training continues exactly where it paused rather than restarting
    # cold from epoch 0.
    # ------------------------------------------------------------------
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
                f"target epochs ({epochs}); nothing to do. Raise `epochs` "
                f"to keep training further."
            )
    else:
        log("No checkpoint found (or resume=False) -- starting fresh.")

    best_model_path = os.path.join(MODEL_OUTPUT_DIR, "lstm_corrector.pt")
    scalers_save_path = os.path.join(MODEL_OUTPUT_DIR, "lstm_corrector_scalers.joblib")

    run_epoch_loop(
        model,
        optimizer,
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
# Automatic hyperparameter tuning (Optuna)
# ----------------------------------------------------------------------
# Requires: pip install optuna
#
# What gets tuned: learning rate, weight decay (L2 regularization),
# dropout, hidden_size, num_layers, batch_size -- these are the knobs
# most relevant to the overfitting pattern you saw (train_loss still
# falling, val_loss plateaued): weight_decay/dropout fight overfitting
# directly, lr/hidden_size/num_layers/batch_size affect how well the
# model can fit at all.
#
# Data (bus_data, route_model, samples, scalers) is loaded/built ONCE
# up front and reused across all trials -- only the model+optimizer are
# rebuilt per trial, so a 30-trial search doesn't redo the 10-15 min
# sample-building step 30 times.
def make_objective(
    route_id, train_ds, val_ds, scalers, device, epochs_per_trial, trial_patience
):
    def objective(trial):
        lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
        dropout = trial.suggest_float("dropout", 0.0, 0.5)
        hidden_size = trial.suggest_categorical("hidden_size", [32, 64, 128, 256])
        num_layers = trial.suggest_int("num_layers", 1, 3)
        batch_size = trial.suggest_categorical("batch_size", [128, 256, 512])

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

        model, optimizer = build_model_and_optimizer(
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
            train_loader,
            val_loader,
            train_ds,
            val_ds,
            scalers,
            device,
            epochs=epochs_per_trial,
            patience=trial_patience,
            checkpoint_path=None,  # trials don't touch your real checkpoint
            best_model_path=None,  # trials don't overwrite your best model
            scalers_save_path=None,
            trial=trial,  # enables pruning
            verbose=False,  # keep trial logs short; Optuna logs the summary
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
    """
    Runs Optuna hyperparameter search, then (by default) trains a final
    full model using the best hyperparameters found.

    n_trials: how many hyperparameter combinations to try.
    epochs_per_trial: capped lower than a full run (50) since we mainly
        need enough epochs to see which combos are clearly worse --
        the median pruner will kill bad trials even earlier than this.
    trial_patience: early-stopping patience WITHIN a trial (shorter
        than the full run's patience=7, since trials are meant to be
        quick signals, not fully-converged models).
    train_best_after: if True, automatically calls train() with the
        best found hyperparameters for a full run (resume=False, since
        this is a fresh run with new hyperparameters, not a resume of
        whatever's in CHECKPOINT_PATH; use_sample_cache=True, since the
        samples themselves are unaffected by hyperparameters and were
        already built earlier in this same function).
    train_max_trips / val_max_trips: caps passed through to
        get_samples_and_scalers() when the cache needs to be (re)built --
        how many trips (not samples) to draw each split from. Only
        take effect on a cache miss/rebuild.
    """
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

    bus_data, route_model = load_route_data(route_id)
    train_samples, val_samples, scalers = get_samples_and_scalers(
        route_id,
        bus_data,
        route_model,
        use_sample_cache=True,
        train_max_trips=train_max_trips,
        val_max_trips=val_max_trips,
    )
    train_ds = CorrectionDataset(train_samples, scalers)
    val_ds = CorrectionDataset(val_samples, scalers)

    objective = make_objective(
        route_id, train_ds, val_ds, scalers, device, epochs_per_trial, trial_patience
    )

    # SQLite storage + a fixed study name means this is resumable: if
    # the process is interrupted partway through the search, calling run_hpo()
    # again picks up existing completed trials from optuna_study.db
    # instead of starting the search over from trial 0.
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
            resume=False,  # fresh checkpoint -- new hyperparameters
            use_sample_cache=True,  # but reuse the already-built samples
            train_max_trips=train_max_trips,
            val_max_trips=val_max_trips,
            hidden_size=best["hidden_size"],
            num_layers=best["num_layers"],
            dropout=best["dropout"],
            weight_decay=best["weight_decay"],
        )

    return study


if __name__ == "__main__":
    # Run hyperparameter search first, then automatically train the
    # final model for 100 epochs using the best hyperparameters found.
    # Early stopping (patience) and checkpoint resume/save logic remain
    # active during that final run -- they're built into train() /
    # run_epoch_loop() regardless of which hyperparameters are used.
    # Sample building only happens once (cached to SAMPLES_CACHE_PATH)
    # and is reused across every HPO trial and the final training run.
    """
    run_hpo(
        route_id=330011,
        n_trials=30,
        epochs_per_trial=15,
        trial_patience=4,
        train_best_after=True,
        final_epochs=100,
        final_patience=7,
    )
    """
    train(
        route_id=330011,
        epochs=100,
        batch_size=256,
        lr=5e-4,
        patience=10,
        resume=False,
        use_sample_cache=True,
        train_max_trips=5000,
        val_max_trips=500,
        hidden_size=128,
        num_layers=2,
        dropout=0.06,
        weight_decay=0.0,
    )
