"""Compare stronger baselines on V9 development data (not frozen V11)."""
from __future__ import annotations

import argparse
from pathlib import Path

from simshift_q.benchmarks.v02 import run_development


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path, default=Path("results/benchmarks/v02_v9_development"))
    parser.add_argument("--methods", default="ridge,histgb,lightgbm,dlinear_covariate,frozen_patchtst_v9",
                        help="Comma-separated: ridge,histgb,lightgbm,dlinear_covariate,frozen_patchtst_v9")
    parser.add_argument("--quick", action="store_true", help="Faster smoke run, not final benchmark")
    args = parser.parse_args()
    valid = {"ridge", "histgb", "lightgbm", "dlinear_covariate", "frozen_patchtst_v9"}
    methods = tuple(name.strip() for name in args.methods.split(",") if name.strip())
    if not methods or any(name not in valid for name in methods) or len(methods) != len(set(methods)):
        parser.error("--methods must be a unique, nonempty subset of " + ", ".join(sorted(valid)))
    out = args.out if args.out.is_absolute() else args.root / args.out
    summary = run_development(args.root, out, methods=methods, quick=args.quick)
    print("\nV9 DEVELOPMENT ONLY — not V11 and not held-out SOTA evidence")
    print(summary.round(4).to_string(index=False))
    print(f"\nSaved run scores, predictions and provenance to: {out.resolve()}")


if __name__ == "__main__":
    main()
