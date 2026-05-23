#!/usr/bin/env python3
"""Validate condition/run balance for fMRI RSA."""

from __future__ import annotations

import argparse
import pandas as pd


def validate_design(events_tsv: str, condition_col: str, run_col: str) -> None:
    df = pd.read_csv(events_tsv, sep="\t")
    missing = [c for c in [condition_col, run_col] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    counts = df.groupby([condition_col, run_col]).size().unstack(fill_value=0)
    print("\nCondition × run counts:")
    print(counts)

    bad = counts[(counts == 0).any(axis=1)]
    if len(bad):
        print("\nWARNING: These conditions are missing from at least one run:")
        print(bad)
        print("Crossnobis over run may be invalid for these conditions.")
    else:
        print("\nOK: every condition appears in every run.")

    print("\nTrials per condition:")
    print(df.groupby(condition_col).size().sort_values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("events_tsv")
    parser.add_argument("--condition-col", default="condition")
    parser.add_argument("--run-col", default="run")
    args = parser.parse_args()
    validate_design(args.events_tsv, args.condition_col, args.run_col)
