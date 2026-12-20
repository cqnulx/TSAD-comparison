"""Run an experiment from a separate time-series benchmark checkout."""

import argparse
import re
import shlex
import subprocess
import sys
from pathlib import Path

from . import resolve

MODES = ("detect_score", "detect_label")
ALIASES = {"OCSVM": "ocsvmski", "HBOS": "hbosski", "PCA": "pcaodetectorski"}


def command(root, method, dataset, mode="detect_score"):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", method):
        raise ValueError("Invalid experiment name")
    try:
        method = resolve(method)
    except ValueError:
        # External checkouts may define additional experiment names.
        pass
    if mode not in MODES or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", dataset):
        raise ValueError("Invalid detection mode or dataset name")
    folder = Path(root) / "scripts" / "multivariate_detection" / mode / f"{dataset}_script"
    script = folder / (ALIASES.get(method, method) + ".sh")
    if method == "IsolationForest" and not script.exists():
        script = folder / "isolationforestski.sh"
    if not script.is_file():
        raise ValueError(f"No experiment script for {method} in {folder}")
    argv = shlex.split(script.read_text(encoding="utf8"))
    if argv[:2] != ["python", "./scripts/run_benchmark.py"] or argv.count("--model-name") != 1:
        raise ValueError(f"Unrecognized experiment: {script}")
    return [sys.executable, *argv[1:]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Local benchmark checkout")
    parser.add_argument("--method", required=True, help="Detector name or external script stem")
    parser.add_argument("--dataset", required=True, help="Dataset name, e.g. MSL or PSM")
    parser.add_argument("--mode", choices=MODES, default=MODES[0])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        argv = command(args.root, args.method, args.dataset, args.mode)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(shlex.join(argv), flush=True)
    if not args.dry_run:
        subprocess.run(argv, cwd=args.root, check=True)


if __name__ == "__main__":
    main()
