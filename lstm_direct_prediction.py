import argparse
import os
import pickle
import random
import joblib
import numpy as np
import torch
from collections import defaultdict
from pathlib import Path
from tqdm import tqdm

# ----------------------------------------------------------------------
# Pull the exact building blocks used at training time out of the
# direct-model training script, instead of re-implementing them here,
# so the prediction pipeline can never silently drift out of sync with
# how the model was trained.
#
# NOTE: adjust this import to match whatever filename you saved the
# direct training script as (e.g. if it's lstm_direct_local.py, use
# `from lstm_direct_local import (...)` instead). It has to be an
# importable module name -- Python import statements use the filename
# without the .py extension.
#
# NOTE: importing that module runs its module-level code (BASE_DIR
# detection, directory creation, etc.) since that isn't guarded behind
# `if __name__ == "__main__":`. It won't crash anything, but you may
# see it create/touch its own BASE_DIR-based folders on import -- the
# paths actually used below are all relative, independent of that.
# ----------------------------------------------------------------------
from lstm_direct import (
    build_trip_sequence,
    build_past_window,
    LSTMTimePredictor,
    encode_static,
    PAST_WINDOW,
)

# ----------------------------------------------------------------------
# Paths -- all relative, matching evaluate.py, assuming this script is
# run from the folder that contains Filtered_Data/ and results/.
#
# Only difference from the RBF+correction prediction script: there's
# no RBF model, and everything points at the LSTM_Direct output
# folders instead of Relative_Time / LSTM_Correction.
# ----------------------------------------------------------------------
ROUTE_ID = 330011

BUS_DATA_PATH = "Filtered_Data/non_interpolated/with_distance_trip_id_based_route.pkl"
LSTM_MODEL_PATH = "Filtered_Data/Curves/LSTM_Direct/lstm_direct.pt"
SCALERS_PATH = "Filtered_Data/Curves/LSTM_Direct/lstm_direct_scalers.joblib"
BEST_PARAMS_PATH = "results/LSTM_Direct/best_hparams.joblib"

RESULTS_DIR = Path("results/LSTM_Direct")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----------------------------------------------------------------------
# Sampling config
# ----------------------------------------------------------------------
DEFAULT_SAMPLES_PER_GROUP = 100  # override with --samples-per-group N
FORESIGHT = 20

# Trip *start-time* windows (in seconds-since-midnight, matching the
# units build_trip_sequence()/time_to_seconds() already use for `t`).
# Each window is sampled separately, and each window is further split
# into weekday vs. weekend, giving 8 groups total.
TIME_BUCKETS = {
    "07-09": (7 * 3600, 9 * 3600),
    "1030-1330": (10.5 * 3600, 13.5 * 3600),
    "1530-1830": (15.5 * 3600, 18.5 * 3600),
    "19-21": (19 * 3600, 21 * 3600),
}


def get_time_bucket(start_t):
    for name, (lo, hi) in TIME_BUCKETS.items():
        if lo <= start_t <= hi:
            return name
    return None


# ----------------------------------------------------------------------
# Model loading -- no RBF model to load/fix-dtype for the direct
# approach, just the LSTM + its scalers.
# ----------------------------------------------------------------------
def load_models(route_id):
    print("Loading direct LSTM model + scalers...")
    scalers = joblib.load(SCALERS_PATH)

    # Reconstruct the same architecture the checkpoint was trained
    # with. If run_hpo() was used, best_hparams.joblib records the
    # winning hidden_size/num_layers/dropout -- without it we'd be
    # guessing, and a mismatch fails loudly at load_state_dict().
    if os.path.exists(BEST_PARAMS_PATH):
        best = joblib.load(BEST_PARAMS_PATH)
        hidden_size = best["hidden_size"]
        num_layers = best["num_layers"]
        dropout = best["dropout"]
        print(
            f"  -> using architecture from {BEST_PARAMS_PATH}: "
            f"hidden_size={hidden_size}, num_layers={num_layers}, dropout={dropout}"
        )
    else:
        # Matches train()'s defaults in the direct training script.
        hidden_size, num_layers, dropout = 256, 2, 0.2
        print(
            f"  -> {BEST_PARAMS_PATH} not found, assuming train() defaults: "
            f"hidden_size={hidden_size}, num_layers={num_layers}, dropout={dropout}"
        )

    static_dim = (
        len(scalers["cont_idx"]) + 1 + 7
    )  # continuous + is_weekend + 7 weekday one-hot
    lstm_model = LSTMTimePredictor(
        seq_feat_dim=3,
        static_feat_dim=static_dim,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
    )
    lstm_model.load_state_dict(torch.load(LSTM_MODEL_PATH, map_location=DEVICE))
    lstm_model.to(DEVICE)
    lstm_model.eval()

    return lstm_model, scalers


# ----------------------------------------------------------------------
# Grouped sampling -- buckets every trip by (weekday/weekend, start-time
# window) using the SAME cleaned sequence build_samples() used at
# training time, then randomly samples up to n_per_group trip keys per
# bucket. Bucketing has to happen on the cleaned sequence (not raw trip
# dicts) since start time / weekday / is_weekend are read off seq[0],
# and "start" only means something after departure-trimming.
# ----------------------------------------------------------------------
def build_grouped_samples(bus_data, route_id, n_per_group):
    buckets = defaultdict(list)
    skipped = 0

    for trip_key, trip_dict in bus_data[route_id].items():
        seq = build_trip_sequence(trip_dict)
        if len(seq) < 2:
            skipped += 1
            continue

        start_t = seq[0][0]
        is_weekend = bool(seq[0][4])
        bucket_name = get_time_bucket(start_t)
        if bucket_name is None:
            continue  # trip starts outside all 4 windows of interest

        day_type = "weekend" if is_weekend else "weekday"
        buckets[(day_type, bucket_name)].append(trip_key)

    print(f"Bucketed trips ({skipped} skipped, too short after cleaning):")
    grouped_samples = {}
    for day_type in ("weekday", "weekend"):
        for bucket_name in TIME_BUCKETS:
            key = (day_type, bucket_name)
            candidates = buckets.get(key, [])
            k = min(n_per_group, len(candidates))
            grouped_samples[key] = random.sample(candidates, k=k)
            print(
                f"  {day_type:>7} {bucket_name}: {len(candidates)} candidates -> sampled {k}"
            )

    return grouped_samples


# ----------------------------------------------------------------------
# Test pool -- built from the SAME cleaned sequence build_samples() used
# at training time (departure-trimmed, stationary/gap/speed filtered),
# not raw sorted pairs, since the LSTM's past-window features only make
# sense on that cleaned data.
# ----------------------------------------------------------------------
def build_test_pool(bus_data, route_id, trip_keys):
    trips = {k: bus_data[route_id][k] for k in trip_keys}
    test_pool = []
    skipped = 0
    for trip_dict in trips.values():
        seq = build_trip_sequence(trip_dict)
        # Only real requirement: at least 1 anchor + 1 future point.
        # PAST_WINDOW no longer gates eligibility -- short/early-trip
        # history is handled via padding (build_past_window), matching
        # how build_samples() builds training data.
        if len(seq) < 2:
            skipped += 1
            continue
        test_pool.append(seq)
    print(
        f"Built test pool: {len(test_pool)} usable trips, {skipped} skipped "
        f"(no departure or fewer than 2 points after cleaning)."
    )
    return test_pool


# ----------------------------------------------------------------------
# Core prediction: for one anchor point and a batch of future target
# points, get the direct model's elapsed-time prediction and compute
# the error against the real elapsed time.
#
# No RBF pass anywhere -- the model predicts tgt_t - cur_t directly, so
# there's no baseline/correction split, just one prediction per target.
#
# Sign convention (matches evaluate.py / the RBF+correction script):
# error = predicted - real.
# ----------------------------------------------------------------------
@torch.no_grad()
def predict_anchor_batch(lstm_model, scalers, seq, anchor_idx, target_idxs, device):
    cur_t, cur_d, cur_v, weekday, is_weekend = seq[anchor_idx]

    # Variable-length, zero-padded history -- identical construction to
    # build_samples() in the training script, so anchors near trip
    # start (where fewer than PAST_WINDOW real points exist yet) get
    # whatever real history is available instead of being unusable.
    # real_len tells the model (via pack_padded_sequence inside
    # LSTMTimePredictor.forward) exactly which rows are real.
    seq_feats, real_len = build_past_window(seq, anchor_idx, cur_t, cur_d)
    seq_norm = (seq_feats - scalers["seq_mean"]) / scalers["seq_std"]

    departure_t = seq[0][0]
    time_since_departure = cur_t - departure_t

    direct_errors = []
    rel_direct_errors = []

    batch_static = []
    batch_meta = []  # (tgt_d, real_time_diff)

    for j in target_idxs:
        tgt_t, tgt_d, _, _, _ = seq[j]

        if tgt_d < cur_d:
            continue

        real_time_diff = tgt_t - cur_t

        # Same static feature layout/order as build_samples() in the
        # direct training script:
        # [cur_d, tgt_d, tgt_d-cur_d, cur_v, is_weekend, weekday,
        #  cur_t, real_len, time_since_departure]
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
        batch_static.append(encode_static(static_feats, scalers))
        batch_meta.append((tgt_d, real_time_diff))

    if batch_static:
        batch_n = len(batch_static)

        seq_tensor = torch.tensor(
            seq_norm, dtype=torch.float32, device=device
        ).unsqueeze(0)
        seq_tensor = seq_tensor.repeat(batch_n, 1, 1)
        static_tensor = torch.tensor(
            np.stack(batch_static), dtype=torch.float32, device=device
        )
        # Same real_len for every row in this batch -- they're all the
        # same anchor, just different target points.
        lengths_tensor = torch.full((batch_n,), real_len, dtype=torch.int64)

        pred_norm = lstm_model(seq_tensor, static_tensor, lengths_tensor).cpu().numpy()
        pred_time = pred_norm * scalers["target_std"] + scalers["target_mean"]

        for (tgt_d, real_time_diff), pred in zip(batch_meta, pred_time):
            error_direct = float(pred) - real_time_diff
            direct_errors.append([tgt_d, error_direct])
            rel_direct_errors.append([tgt_d - cur_d, error_direct])

    return direct_errors, rel_direct_errors


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description="Grouped (time-of-day x weekday/weekend) direct-LSTM evaluation."
    )
    parser.add_argument(
        "--samples-per-group",
        type=int,
        default=DEFAULT_SAMPLES_PER_GROUP,
        help=(
            "Max trips to sample per (weekday/weekend x time-window) group "
            f"(default: {DEFAULT_SAMPLES_PER_GROUP}). Use a small number "
            "like 10 for a quick smoke test."
        ),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    samples_per_group = args.samples_per_group

    bus_data = pickle.load(open(BUS_DATA_PATH, "rb"))
    lstm_model, scalers = load_models(ROUTE_ID)
    print("All data and models loaded.")

    # NOTE: this now uses its own grouped-sample cache
    # (results/grouped_samples_n<N>.pickle), same file/format as the
    # RBF+correction prediction script. Run that script first with the
    # same --samples-per-group value if you want this direct-LSTM run
    # evaluated on the identical set of trips for a fair comparison --
    # otherwise this will independently bucket+sample its own set.
    samples_path = Path(f"results/grouped_samples_n{samples_per_group}.pickle")
    if samples_path.exists():
        print("grouped samples loaded")
        with open(samples_path, "rb") as f:
            grouped_trip_keys = pickle.load(f)
    else:
        print(
            f"grouped samples not found, creating new samples (n={samples_per_group}/group)"
        )
        grouped_trip_keys = build_grouped_samples(bus_data, ROUTE_ID, samples_per_group)
        samples_path.parent.mkdir(parents=True, exist_ok=True)
        with open(samples_path, "wb") as f:
            pickle.dump(grouped_trip_keys, f)
        print(f"grouped samples created and saved to {samples_path}")

    for (day_type, bucket_name), trip_keys in grouped_trip_keys.items():
        print(f"\n=== Group: {day_type} {bucket_name} ({len(trip_keys)} trips) ===")
        if not trip_keys:
            print("  -> no trips in this group, skipping.")
            continue

        test_pool = build_test_pool(bus_data, ROUTE_ID, trip_keys)

        direct_results, rel_direct_results = [], []

        for seq in tqdm(
            test_pool, desc=f"{day_type} {bucket_name} (foresight={FORESIGHT})"
        ):
            n = len(seq)
            for i in range(0, n - 1):
                target_idxs = range(i + 1, min(i + 1 + FORESIGHT, n))
                if not target_idxs:
                    continue

                direct_e, rel_direct_e = predict_anchor_batch(
                    lstm_model, scalers, seq, i, target_idxs, DEVICE
                )
                direct_results.extend(direct_e)
                rel_direct_results.extend(rel_direct_e)

        # NOTE: filenames kept identical in stem to the RBF+correction
        # prediction script's grouped output ("_for_next_<foresight>_
        # <day_type>_<bucket>") so compare_mae_across_methods() in the
        # plotting script can line these up with the other methods --
        # only the parent folder (results/LSTM_Direct) differs.
        suffix = f"{day_type}_{bucket_name}"
        with open(
            RESULTS_DIR
            / f"route_distance_results_for_next_{FORESIGHT}_{suffix}.pickle",
            "wb",
        ) as f:
            pickle.dump(direct_results, f)
        with open(
            RESULTS_DIR
            / f"relative_distance_results_for_next_{FORESIGHT}_{suffix}.pickle",
            "wb",
        ) as f:
            pickle.dump(rel_direct_results, f)

        print(f"Saved direct-LSTM evaluation results for {suffix}")


if __name__ == "__main__":
    main()
