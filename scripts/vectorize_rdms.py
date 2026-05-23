#!/usr/bin/env python3
"""Utilities for consistent RDM vectorization."""

from __future__ import annotations

import numpy as np


def get_upper_tri_indices(n_conditions: int) -> tuple[np.ndarray, np.ndarray]:
    return np.triu_indices(n_conditions, k=1)


def vectorize_rdm(rdm: np.ndarray) -> np.ndarray:
    rdm = np.asarray(rdm)
    if rdm.ndim != 2 or rdm.shape[0] != rdm.shape[1]:
        raise ValueError(f"RDM must be square; got shape {rdm.shape}")
    if not np.allclose(rdm, rdm.T, equal_nan=True):
        raise ValueError("RDM must be symmetric before vectorization")
    if not np.allclose(np.diag(rdm), 0, equal_nan=True):
        raise ValueError("RDM diagonal must be zero")
    iu = get_upper_tri_indices(rdm.shape[0])
    vec = rdm[iu]
    if not np.all(np.isfinite(vec)):
        raise ValueError("RDM vector contains non-finite values")
    return vec


def squareform_rdm(vec: np.ndarray, n_conditions: int) -> np.ndarray:
    vec = np.asarray(vec)
    expected = n_conditions * (n_conditions - 1) // 2
    if vec.shape[0] != expected:
        raise ValueError(f"Expected {expected} values, got {vec.shape[0]}")
    rdm = np.zeros((n_conditions, n_conditions), dtype=vec.dtype)
    iu = get_upper_tri_indices(n_conditions)
    rdm[iu] = vec
    rdm[(iu[1], iu[0])] = vec
    return rdm
