"""Command line: python -m additive_interaction data.csv --outcome y --a hdm --b saureus"""
import argparse
import csv
import json
import sys

import numpy as np

from .core import fit_logistic, interaction_measures


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="RERI, AP and SI from a logistic model with an A*B interaction.")
    p.add_argument("csv", help="CSV file with a header row; all used columns must be numeric")
    p.add_argument("--outcome", required=True, help="binary outcome column (0/1)")
    p.add_argument("--a", required=True, help="binary exposure A column (0/1)")
    p.add_argument("--b", required=True, help="binary exposure B column (0/1)")
    p.add_argument("--covariates", default="", help="comma-separated numeric covariate columns")
    p.add_argument("--json", action="store_true", help="print JSON instead of a table")
    args = p.parse_args(argv)

    covs = [c for c in args.covariates.split(",") if c]
    cols = [args.outcome, args.a, args.b] + covs
    rows = []
    with open(args.csv, newline="") as fh:
        for rec in csv.DictReader(fh):
            try:
                rows.append([float(rec[c]) for c in cols])
            except (ValueError, KeyError, TypeError):
                continue  # skip rows with missing or non-numeric values (complete-case analysis)
    if not rows:
        print("No complete rows found.", file=sys.stderr)
        return 2
    data = np.array(rows)
    y, a, b = data[:, 0], data[:, 1], data[:, 2]
    for name, v in (("outcome", y), ("A", a), ("B", b)):
        if not set(np.unique(v)).issubset({0.0, 1.0}):
            print(f"{name} must be coded 0/1.", file=sys.stderr)
            return 2
    X = np.column_stack([np.ones(len(y)), a, b, a * b, data[:, 3:]])
    beta, cov = fit_logistic(X, y)
    res = interaction_measures(beta, cov, 1, 2, 3)
    res["n_used"] = len(y)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"Complete cases: {len(y)}")
        for k in ("OR_A_only", "OR_B_only", "OR_A_and_B", "RERI", "AP", "SI"):
            r = res[k]
            if r["estimate"] is None:
                print(f"{k:11s} not defined (needs OR_A and OR_B above 1 and OR_A_and_B above 1)")
            else:
                print(f"{k:11s} {r['estimate']:8.3f}  (95% CI {r['lower']:.3f} to {r['upper']:.3f})")
        print("RERI above 0, AP above 0 and SI above 1 indicate positive additive interaction.")
        print("Odds ratios approximate risk ratios only for rare outcomes.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
