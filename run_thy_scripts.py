import argparse
import subprocess
import sys
import time

# ----------------------------------------------------------------------
# Scripts to execute in order. Prediction scripts get run first (in any
# order -- whichever runs first builds the shared grouped-sample cache,
# the rest reuse it), then the plotting script runs last so all result
# files exist by the time it globs them.
#
# NOTE: adjust these filenames to match whatever you actually saved
# them as on disk.
# ----------------------------------------------------------------------
PREDICTION_SCRIPTS = [
    "lstm_direct_prediction.py",
    "prediction.py",
    "prediction_time_all_in_one.py",
    "lstm_correction_prediction.py",
]

PLOT_SCRIPT = "plot_em_up.py"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run all grouped prediction scripts, then plot the results."
    )
    parser.add_argument(
        "--samples-per-group",
        type=int,
        default=100,
        help=(
            "Passed through to every prediction script's --samples-per-group "
            "flag, so they all share the same grouped-sample cache and get "
            "evaluated on identical trips. Use a small number like 10 for a "
            "quick end-to-end smoke test. (default: 100)"
        ),
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # (script_path, extra_cli_args) -- plotting script takes no args.
    steps = [
        (script, ["--samples-per-group", str(args.samples_per_group)])
        for script in PREDICTION_SCRIPTS
    ]
    steps.append((PLOT_SCRIPT, []))

    for script, extra_args in steps:
        print("\n" + "=" * 80)
        label = script + (f" {' '.join(extra_args)}" if extra_args else "")
        print(f"Running {label}")
        print("=" * 80)

        start = time.perf_counter()

        result = subprocess.run([sys.executable, script, *extra_args])

        elapsed = time.perf_counter() - start

        print("\n" + "-" * 80)

        if result.returncode != 0:
            print(f"{script} FAILED (exit code {result.returncode})")
            break
        else:
            print(f"{script} completed in {elapsed:.2f} seconds")

    print("\nAll scripts finished.")


if __name__ == "__main__":
    main()
