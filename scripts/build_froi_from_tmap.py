#!/usr/bin/env python3
"""Build subject-specific fROI masks from a localizer t/z map.

This script implements the common group-constrained subject-specific fROI pattern:

    localizer statistic map ∩ parcel mask -> select strongest voxels -> binary fROI mask

Typical usage:

    python build_froi_from_tmap.py \
      --stat-map sub-01_task-localizer_sentences_gt_nonwords_t.nii.gz \
      --parcel-mask language_parcels.nii.gz \
      --brain-mask sub-01_brain_mask.nii.gz \
      --strategy top_percent \
      --top-percent 10 \
      --split-labels \
      --out-dir outputs/frois/sub-01 \
      --prefix sub-01_langloc

The parcel mask can be binary or integer-labeled. With --split-labels, one fROI is
created for each nonzero integer label. Without --split-labels, all nonzero parcel
voxels are treated as a single candidate region.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import nibabel as nib
import numpy as np
import pandas as pd
from nilearn.image import resample_to_img


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stat-map", required=True, help="Localizer t/z/stat map NIfTI.")
    parser.add_argument("--parcel-mask", required=True, help="Binary or labeled parcel mask NIfTI.")
    parser.add_argument("--brain-mask", default=None, help="Optional brain mask NIfTI.")
    parser.add_argument("--resample-masks", action="store_true", help="Resample parcel/brain masks to stat-map space using nearest-neighbor interpolation.")
    parser.add_argument("--strategy", choices=["top_percent", "top_n", "threshold"], default="top_percent")
    parser.add_argument("--top-percent", type=float, default=10.0, help="Percent of candidate voxels to keep for top_percent strategy.")
    parser.add_argument("--top-n", type=int, default=100, help="Number of candidate voxels to keep for top_n strategy.")
    parser.add_argument("--threshold", type=float, default=3.0, help="Statistic threshold for threshold strategy.")
    parser.add_argument("--positive-only", action="store_true", help="Keep only voxels with positive statistic values before selection.")
    parser.add_argument("--two-sided", action="store_true", help="Rank/select by absolute statistic values. Overrides --positive-only for selection.")
    parser.add_argument("--split-labels", action="store_true", help="Create one fROI per nonzero integer label in the parcel mask.")
    parser.add_argument("--min-voxels", type=int, default=5, help="Warn/fail if an fROI has fewer than this many voxels.")
    parser.add_argument("--fail-on-small", action="store_true", help="Exit with an error if any fROI has fewer than --min-voxels voxels.")
    parser.add_argument("--out-dir", required=True, help="Output directory for masks and metadata.")
    parser.add_argument("--prefix", default="froi", help="Output filename prefix.")
    parser.add_argument("--metadata-json", default=None, help="Optional extra JSON metadata file to copy into output metadata.")
    return parser.parse_args()


def load_img(path: str | Path) -> nib.Nifti1Image:
    return nib.load(str(path))


def maybe_resample_mask(mask_img: nib.Nifti1Image, ref_img: nib.Nifti1Image, do_resample: bool) -> nib.Nifti1Image:
    if not do_resample:
        if mask_img.shape[:3] != ref_img.shape[:3] or not np.allclose(mask_img.affine, ref_img.affine):
            raise ValueError(
                "Mask and stat map are not in the same space. "
                "Use --resample-masks if nearest-neighbor resampling is intended."
            )
        return mask_img
    return resample_to_img(mask_img, ref_img, interpolation="nearest", force_resample=True, copy_header=True)


def iter_labels(parcel_data: np.ndarray, split_labels: bool) -> Iterable[tuple[str, np.ndarray]]:
    if split_labels:
        labels = sorted(int(x) for x in np.unique(parcel_data) if x != 0 and np.isfinite(x))
        for label in labels:
            yield f"label-{label}", parcel_data == label
    else:
        yield "all", parcel_data != 0


def select_voxels(values: np.ndarray, strategy: str, top_percent: float, top_n: int, threshold: float, two_sided: bool) -> np.ndarray:
    """Return boolean selection vector over candidate values."""
    if values.size == 0:
        return np.zeros(0, dtype=bool)

    rank_values = np.abs(values) if two_sided else values

    if strategy == "threshold":
        if two_sided:
            return np.abs(values) > threshold
        return values > threshold

    valid = np.isfinite(rank_values)
    if not valid.any():
        return np.zeros(values.shape, dtype=bool)

    if strategy == "top_percent":
        if top_percent <= 0 or top_percent > 100:
            raise ValueError("--top-percent must be in (0, 100].")
        n_keep = max(1, int(np.ceil(valid.sum() * top_percent / 100.0)))
    elif strategy == "top_n":
        n_keep = min(int(top_n), int(valid.sum()))
        if n_keep <= 0:
            raise ValueError("--top-n must be positive.")
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    valid_indices = np.where(valid)[0]
    order = np.argsort(rank_values[valid_indices])[::-1]
    keep_indices = valid_indices[order[:n_keep]]
    selected = np.zeros(values.shape, dtype=bool)
    selected[keep_indices] = True
    return selected


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stat_img = load_img(args.stat_map)
    stat_data = np.asarray(stat_img.get_fdata(), dtype=float)

    parcel_img = maybe_resample_mask(load_img(args.parcel_mask), stat_img, args.resample_masks)
    parcel_data = np.asarray(parcel_img.get_fdata())

    if args.brain_mask:
        brain_img = maybe_resample_mask(load_img(args.brain_mask), stat_img, args.resample_masks)
        brain_data = np.asarray(brain_img.get_fdata()) != 0
    else:
        brain_data = np.ones(stat_data.shape, dtype=bool)

    extra_metadata = {}
    if args.metadata_json:
        extra_metadata = json.loads(Path(args.metadata_json).read_text())

    rows = []
    small = []

    for label_name, parcel_bool in iter_labels(parcel_data, args.split_labels):
        candidate = parcel_bool & brain_data & np.isfinite(stat_data)
        if args.positive_only and not args.two_sided:
            candidate &= stat_data > 0

        coords = np.where(candidate)
        values = stat_data[coords]
        selected_vec = select_voxels(
            values,
            strategy=args.strategy,
            top_percent=args.top_percent,
            top_n=args.top_n,
            threshold=args.threshold,
            two_sided=args.two_sided,
        )

        selected = np.zeros(stat_data.shape, dtype=bool)
        if selected_vec.size:
            selected_coords = tuple(axis[selected_vec] for axis in coords)
            selected[selected_coords] = True

        n_candidate = int(candidate.sum())
        n_selected = int(selected.sum())
        max_stat = float(np.nanmax(values)) if values.size else float("nan")
        min_selected_stat = float(np.nanmin(stat_data[selected])) if n_selected else float("nan")

        out_path = out_dir / f"{args.prefix}_{label_name}_froi.nii.gz"
        nib.save(nib.Nifti1Image(selected.astype(np.uint8), stat_img.affine, stat_img.header), out_path)

        row = {
            "label": label_name,
            "mask_file": str(out_path),
            "stat_map": str(args.stat_map),
            "parcel_mask": str(args.parcel_mask),
            "brain_mask": str(args.brain_mask) if args.brain_mask else "",
            "strategy": args.strategy,
            "top_percent": args.top_percent if args.strategy == "top_percent" else "",
            "top_n": args.top_n if args.strategy == "top_n" else "",
            "threshold": args.threshold if args.strategy == "threshold" else "",
            "positive_only": bool(args.positive_only),
            "two_sided": bool(args.two_sided),
            "n_candidate_voxels": n_candidate,
            "n_selected_voxels": n_selected,
            "max_candidate_stat": max_stat,
            "min_selected_stat": min_selected_stat,
            **extra_metadata,
        }
        rows.append(row)

        if n_selected < args.min_voxels:
            small.append((label_name, n_selected))

    meta = pd.DataFrame(rows)
    meta_path = out_dir / f"{args.prefix}_froi_metadata.tsv"
    meta.to_csv(meta_path, sep="\t", index=False)

    if small:
        msg = "Some fROIs are smaller than the requested minimum: " + ", ".join(f"{x}={n}" for x, n in small)
        if args.fail_on_small:
            raise RuntimeError(msg)
        print(f"[warning] {msg}")

    print(f"[done] wrote {len(rows)} fROI mask(s)")
    print(f"[done] metadata: {meta_path}")


if __name__ == "__main__":
    main()
