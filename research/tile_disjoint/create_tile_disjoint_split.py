#!/usr/bin/env python3
"""Create a reproducible LC25000-clean-annotation-disjoint train/val/test split.

Run from within the user's git repository:
    python research/tile_disjoint/create_tile_disjoint_split.py \
      --dataset-root "$HOME/Datasets/kaggle/lc25000/lung_colon_image_set" \
      --annotation-csv source_tile_audit_outputs/lc25000_image_groups.csv

This script DOES NOT alter the two existing saved splits or train models.
The LC25000-clean annotations are a manually reviewed proxy for original tiles;
this protocol does not guarantee patient-, slide-, or institution-disjointness.
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from lc25000_source_tile_overlap_audit import (  # noqa: E402
    CLASS_ORDER,
    ordered_annotation,
    read_annotation,
    read_split,
    sha256,
)


def assign_groups(ordered, seed):
    """Split annotated original-tile groups, stratifying on group-level class."""
    group_info = (
        ordered.groupby("group_id", sort=True)
        .agg(label=("label", "first"), n_images=("original_index", "size"))
        .reset_index()
    )
    counts = ordered.groupby("group_id")["label"].nunique()
    if (counts != 1).any():
        raise ValueError("At least one group_id spans multiple tissue classes. "
                         "Class-stratified group allocation is not valid without review.")
    if group_info["label"].nunique() != len(CLASS_ORDER):
        raise ValueError("Expected five tissue classes in tile annotations")
    if group_info.group_id.nunique() != len(group_info):
        raise ValueError("Duplicate group IDs in group summary")
    for _, df in group_info.groupby("label"):
        if len(df) < 10:
            raise ValueError("Insufficient groups in a class for stratified three-way splitting")

    group_ids = group_info["group_id"].to_numpy()
    labels = group_info["label"].to_numpy()
    train_groups, temp_groups = train_test_split(
        group_ids, test_size=0.30, random_state=seed, stratify=labels
    )
    temp = group_info.set_index("group_id").loc[temp_groups]
    val_groups, test_groups = train_test_split(
        temp_groups, test_size=0.50, random_state=seed, stratify=temp["label"].to_numpy()
    )
    group_sets = {
        "train": set(map(int, train_groups)),
        "validation": set(map(int, val_groups)),
        "test": set(map(int, test_groups)),
    }
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if group_sets[a] & group_sets[b]:
            raise AssertionError(f"{a}/{b}: shared annotated tile groups")

    assignments = ordered[["original_index", "join_key", "label", "group_id"]].copy()
    assignments["partition"] = ""
    for part, gids in group_sets.items():
        assignments.loc[assignments.group_id.isin(gids), "partition"] = part
    if (assignments.partition == "").any():
        raise AssertionError("Some images are unassigned")

    parts = {}
    for part, key in (("train", "train_idx"), ("validation", "val_idx"), ("test", "test_idx")):
        parts[key] = np.sort(assignments.loc[assignments.partition == part,
                                             "original_index"].to_numpy(dtype=np.int64))
    idx_list = np.concatenate(list(parts.values()))
    if len(idx_list) != 25000 or len(np.unique(idx_list)) != 25000:
        raise AssertionError("The three partitions must cover each of 25,000 images exactly once")
    if np.min(idx_list) != 0 or np.max(idx_list) != 24999:
        raise AssertionError("Unexpected image index range")

    table = (
        assignments.groupby(["partition", "label"], observed=True)
        .agg(images=("original_index", "size"), tile_groups=("group_id", "nunique"))
        .reset_index()
    )
    group_count = assignments.groupby("group_id")["partition"].nunique()
    overlaps = {
        "train_validation": len(group_sets["train"] & group_sets["validation"]),
        "train_test": len(group_sets["train"] & group_sets["test"]),
        "validation_test": len(group_sets["validation"] & group_sets["test"]),
        "groups_in_multiple_partitions": int((group_count > 1).sum()),
    }
    if any(overlaps.values()):
        raise AssertionError(f"Annotated source-tile groups overlap: {overlaps}")
    return parts, assignments, table, overlaps, group_info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True,
                        help="Root of original 25,000 image files; index order is verified")
    parser.add_argument("--annotation-csv", type=Path,
                        default=Path("source_tile_audit_outputs/lc25000_image_groups.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("saved_splits/tile_disjoint"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/tile_disjoint"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true",
                        help="Replace files from a previous run (avoid unless deliberately regenerating)")
    args = parser.parse_args()
    if not args.annotation_csv.is_file():
        parser.error(f"Annotation file missing: {args.annotation_csv}. Run the prior source-tile audit first.")
    annotation = read_annotation(args.annotation_csv)
    ordered = ordered_annotation(annotation, dataset_root=args.dataset_root)
    if len(ordered) != 25000:
        raise ValueError("Dataset mapping must contain 25,000 images")
    parts, assignments, summary, overlaps, groups = assign_groups(ordered, args.seed)
    out_npz = args.output_dir / "LC25000_tile_disjoint_split.npz"
    out_summary = args.results_dir / "split_summary.csv"
    out_overlap = args.results_dir / "overlap_validation.json"
    out_assignments = args.results_dir / "tile_split_assignments.csv"
    out_manifest = args.results_dir / "split_manifest.json"
    output_files = [out_npz, out_summary, out_overlap, out_assignments, out_manifest]
    existing = [p for p in output_files if p.exists()]
    if existing and not args.force:
        raise FileExistsError("Output files already exist; refusing to overwrite: " +
                              ", ".join(map(str, existing)) + ". Use --force deliberately if needed.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(out_npz, **parts)
    verified_parts = read_split(out_npz)
    if any(not np.array_equal(verified_parts[k], parts[k]) for k in parts):
        raise AssertionError("Saved NPZ failed read-back verification")
    summary.to_csv(out_summary, index=False)
    assignments.sort_values("original_index").to_csv(out_assignments, index=False)
    out_overlap.write_text(json.dumps(overlaps, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": args.seed,
        "protocol": "LC25000-clean annotation group-disjoint, group-level class stratification",
        "group_level_split": "70% train, 15% validation, 15% test approximately; actual image counts may vary",
        "index_mapping": "verified against original image filenames and project class order",
        "images": int(len(assignments)),
        "annotated_tile_groups": int(groups.group_id.nunique()),
        "partition_images": {p: int(len(parts[k])) for p, k in
                             (("train", "train_idx"), ("validation", "val_idx"), ("test", "test_idx"))},
        "source_annotation_sha256": sha256(args.annotation_csv),
        "source_annotation_file": str(args.annotation_csv),
        "output_npz_sha256": sha256(out_npz),
        "overlap_checks": overlaps,
        "limitations": ["Group IDs are annotations, not guaranteed patient/slide IDs",
                        "Previous pretrained checkpoints must not be tested on the new split"],
    }
    out_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Mapped {len(assignments):,} images and {groups.group_id.nunique():,} annotated groups")
    print("SPLIT SUMMARY (image counts may differ from exact 70/15/15 due to group sizes):")
    print(summary.to_string(index=False))
    print("TOTALS:", manifest["partition_images"])
    print("OVERLAP VALIDATION:", overlaps)
    print("WROTE:", out_npz, out_summary, out_overlap, out_assignments, out_manifest, sep="\n  ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
