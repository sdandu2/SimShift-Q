"""Read-only, post-hoc V12 diagnostic figures and report.

Example (from SimShift-Q project root):
    python scripts/analyze_v12_results.py

This command does NOT refreeze, generate, evaluate, or train models. The input
frozen results folder is never modified, and output folder overwrites fail.
"""
from __future__ import annotations
import argparse
from pathlib import Path
from simshift_q.benchmarks.v12_diagnostics import analyze_v12


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output',type=Path,default=None,
                        help='New diagnostics directory, relative to project root')
    parser.add_argument('--threshold',type=float,default=.5,
                        help='Descriptive zero-run false-delivery prediction cutoff in pairs')
    parser.add_argument('--bootstrap',type=int,default=2000,
                        help='Paired family bootstrap draws (default: 2000, seed 31)')
    args=parser.parse_args()
    result=analyze_v12(args.root,output=args.output,
                       threshold=args.threshold,n_bootstrap=args.bootstrap)
    print('V12 POST-HOC DIAGNOSTICS — no retraining, no new test claims')
    print(f"Validated: {result['runs']} test runs, {result['families']} independent families, {result['models']} frozen methods")
    print(f"Saved {len(result['tables'])} tables + {result['charts']} charts")
    print('Report:',result['directory']/'REPORT.md')
    print('Original V12 frozen results: unchanged')


if __name__=='__main__':
    main()
