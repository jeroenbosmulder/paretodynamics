"""Reproduce the Tazuku 01 Wang–Landau figures from this directory."""

from pathlib import Path
import argparse
import os
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--resample",
        action="store_true",
        help="Replace the ten count files with a full new run before analysis",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Also rerun cell MFA at 0.999 and overlay temperature plots",
    )
    args = parser.parse_args()
    scripts = ["estimate", "bound", "check", "temp", "critical"]
    if args.resample:
        scripts.insert(0, "sampling")
    if args.compare:
        scripts.extend(["replay", "overlay"])
    for script in scripts:
        print(f"Running {script}.py", flush=True)
        subprocess.run(
            [sys.executable, script + ".py"],
            check=True,
            cwd=Path(__file__).resolve().parent,
            env=dict(os.environ, MPLBACKEND="Agg"),
        )


if __name__ == "__main__":
    main()
