"""Train anomaly detectors on one time series and write pointwise test scores."""

import argparse
from pathlib import Path

import numpy as np

from . import ADDITIONAL, BASELINES, GROUPS, METHODS, detect, resolve
from .base import matrix
from .data import demo, load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choose = parser.add_mutually_exclusive_group()
    # Accept earlier group selectors in existing batch jobs.
    groups = {**GROUPS, "paper": ("SpectralMixer", *BASELINES), "additional": ADDITIONAL}
    choose.add_argument("--group", choices=groups, metavar="{" + ",".join(GROUPS) + "}")
    choose.add_argument("--method", nargs="+", help="One or more detector names")
    parser.add_argument("--list", action="store_true", help="Show registered models and exit")
    parser.add_argument("--train", type=Path, help="Training input: numeric CSV or NPY")
    parser.add_argument("--test", type=Path, help="Test input with the same columns as train")
    parser.add_argument("--labels", type=Path, help="Optional binary test labels, one per row")
    parser.add_argument("--output", type=Path, default=Path("scores.csv"))
    args = parser.parse_args()
    if args.list:
        for group, names in GROUPS.items():
            print(f"{group}: {', '.join(names)}")
        return
    if bool(args.train) != bool(args.test) or (args.labels and not args.test):
        parser.error("Provide --train and --test together; --labels requires both.")
    for source in (args.train, args.test, args.labels):
        if source and source.resolve() == args.output.resolve():
            parser.error("Choose an output path distinct from all inputs.")
    try:
        methods = groups.get(args.group, METHODS)
        if args.method:
            methods = tuple(dict.fromkeys(resolve(n) for n in args.method))
        if args.train:
            train, test = matrix(load(args.train)), matrix(load(args.test))
            labels = None
            if args.labels:
                values = matrix(load(args.labels))
                if values.shape != (len(test), 1) or set(np.unique(values)) != {0, 1}:
                    parser.error("Supply one 0/1 label per test row, with both classes present.")
                labels = values[:, 0]
        else:
            print("Synthetic demo: 384 training rows, 128 test rows, 3 channels.")
            train, test, labels = demo()
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if labels is not None:
        from sklearn.metrics import average_precision_score, roc_auc_score

    import torch

    torch.set_num_threads(min(torch.get_num_threads(), 4))
    results = []
    for name in methods:
        scores = detect(train, test, name)
        results.append(scores)
        message = name
        if labels is not None:
            message += f"  AUROC={roc_auc_score(labels,scores):.4f}  AP={average_precision_score(labels,scores):.4f}"
        print(message, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        args.output, np.column_stack(results), delimiter=",", header=",".join(methods), comments=""
    )
    print(f"Wrote {len(test)} rows x {len(methods)} detectors to {args.output}")


if __name__ == "__main__":
    main()
