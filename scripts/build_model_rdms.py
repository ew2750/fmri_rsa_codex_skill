#!/usr/bin/env python3
"""Build theory-driven model RDMs from condition metadata.

This helper is intentionally simple and transparent. It supports common
categorical and continuous-feature RDMs and saves both square matrices and
upper-triangle vectors with the condition order used.

Example:
    python build_model_rdms.py \
        --metadata condition_metadata.tsv \
        --condition-col condition \
        --model semantic:categorical:semantic_category \
        --model articulatory:continuous:place,manner,voicing \
        --out model_rdms.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances


def parse_model_spec(spec: str) -> Tuple[str, str, List[str]]:
    """Parse NAME:TYPE:COL1,COL2 model spec."""
    parts = spec.split(":", 2)
    if len(parts) != 3:
        raise ValueError(
            f"Invalid model spec {spec!r}. Expected NAME:TYPE:COLUMN[,COLUMN...]"
        )
    name, model_type, cols = parts
    columns = [c.strip() for c in cols.split(",") if c.strip()]
    if not name or not model_type or not columns:
        raise ValueError(f"Invalid model spec {spec!r}.")
    if model_type not in {"categorical", "continuous", "identity"}:
        raise ValueError(
            f"Unsupported model type {model_type!r}. Use categorical, continuous, or identity."
        )
    return name, model_type, columns


def upper_tri_vector(rdm: np.ndarray) -> np.ndarray:
    idx = np.triu_indices_from(rdm, k=1)
    return rdm[idx]


def validate_rdm(name: str, rdm: np.ndarray, n_conditions: int) -> None:
    if rdm.shape != (n_conditions, n_conditions):
        raise ValueError(f"{name}: bad shape {rdm.shape}; expected {(n_conditions, n_conditions)}")
    if not np.all(np.isfinite(rdm)):
        raise ValueError(f"{name}: contains NaN or inf")
    if not np.allclose(rdm, rdm.T):
        raise ValueError(f"{name}: RDM is not symmetric")
    if not np.allclose(np.diag(rdm), 0):
        raise ValueError(f"{name}: diagonal is not zero")
    if np.nanstd(upper_tri_vector(rdm)) == 0:
        raise ValueError(f"{name}: upper triangle is constant; model is not informative")


def build_identity_rdm(n: int) -> np.ndarray:
    rdm = np.ones((n, n), dtype=float)
    np.fill_diagonal(rdm, 0.0)
    return rdm


def build_categorical_rdm(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=object)
    rdm = (values[:, None] != values[None, :]).astype(float)
    np.fill_diagonal(rdm, 0.0)
    return rdm


def build_continuous_rdm(features: np.ndarray, metric: str) -> np.ndarray:
    features = np.asarray(features, dtype=float)
    if features.ndim != 2:
        raise ValueError("Continuous feature matrix must be 2D")
    if np.any(~np.isfinite(features)):
        raise ValueError("Continuous features contain NaN or inf")
    rdm = pairwise_distances(features, metric=metric)
    rdm = (rdm + rdm.T) / 2.0
    np.fill_diagonal(rdm, 0.0)
    return rdm


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", required=True, help="Path to condition_metadata.tsv/csv")
    parser.add_argument("--condition-col", default="condition")
    parser.add_argument("--model", action="append", required=True,
                        help="Model spec NAME:TYPE:COLUMN[,COLUMN...]")
    parser.add_argument("--continuous-metric", default="correlation",
                        help="Distance metric for continuous models")
    parser.add_argument("--out", required=True, help="Output .npz path")
    args = parser.parse_args()

    path = Path(args.metadata)
    sep = "\t" if path.suffix.lower() in {".tsv", ".tab"} else ","
    metadata = pd.read_csv(path, sep=sep)

    if args.condition_col not in metadata.columns:
        raise ValueError(f"Missing condition column {args.condition_col!r}")
    if metadata[args.condition_col].duplicated().any():
        dupes = metadata.loc[metadata[args.condition_col].duplicated(), args.condition_col].tolist()
        raise ValueError(f"Duplicated condition labels: {dupes[:10]}")

    condition_order = metadata[args.condition_col].astype(str).tolist()
    n = len(condition_order)

    arrays: Dict[str, np.ndarray] = {
        "condition_order": np.asarray(condition_order, dtype=object),
    }
    manifest = {
        "metadata": str(path),
        "condition_col": args.condition_col,
        "n_conditions": n,
        "models": {},
    }

    for spec in args.model:
        name, model_type, columns = parse_model_spec(spec)
        missing = [c for c in columns if c not in metadata.columns]
        if missing and model_type != "identity":
            raise ValueError(f"{name}: missing metadata columns {missing}")

        if model_type == "identity":
            rdm = build_identity_rdm(n)
            feature_matrix = np.eye(n)
            metric = "identity_same_different"
        elif model_type == "categorical":
            if len(columns) != 1:
                raise ValueError(f"{name}: categorical model expects exactly one column")
            values = metadata[columns[0]].astype(str).to_numpy()
            rdm = build_categorical_rdm(values)
            feature_matrix = values.astype(object)
            metric = "same_0_different_1"
        else:
            feature_matrix = metadata[columns].to_numpy(float)
            rdm = build_continuous_rdm(feature_matrix, args.continuous_metric)
            metric = args.continuous_metric

        validate_rdm(name, rdm, n)
        arrays[f"{name}_matrix"] = rdm
        arrays[f"{name}_vector"] = upper_tri_vector(rdm)
        arrays[f"{name}_features"] = np.asarray(feature_matrix, dtype=object)
        manifest["models"][name] = {
            "type": model_type,
            "columns": columns,
            "metric": metric,
            "vector_length": int(n * (n - 1) / 2),
        }

    arrays["manifest_json"] = np.asarray(json.dumps(manifest, indent=2), dtype=object)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    print(f"Saved {len(manifest['models'])} model RDM(s) to {out}")


if __name__ == "__main__":
    main()
