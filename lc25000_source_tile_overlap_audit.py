#!/usr/bin/env python3
"""Compare saved LC25000 partitions with LC25000-clean original-tile groups.

The key methodological guardrail is that a saved .npz stores positional image
indices, NOT filenames. These indices must be mapped using the identical image
ordering used by the original LC25000 loader. The user project's code iterates
classes in this order and filenames lexicographically within each class.

Run (from a checkout of the user's repository):
    python lc25000_source_tile_overlap_audit.py --repo-root . --assume-canonical-order

Stronger verification when the original 25,000 image files are present:
    python lc25000_source_tile_overlap_audit.py --repo-root . \
       --dataset-root ./datasets/lc25000

With specific files:
    python lc25000_source_tile_overlap_audit.py \
      --annotation-csv lc25000_image_groups.csv \
      --primary-npz saved_splits/primary.npz \
      --near-npz saved_splits/near.npz \
      --dataset-root /path/to/LC25000

The script does not train models or modify the manuscript. It writes audit
summaries and detailed group-level evidence to --output-dir.
"""

import argparse
import hashlib
import json
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ANNOTATIONS_URL = (
    "https://raw.githubusercontent.com/GeorgeBatch/LC25000-clean/main/"
    "kaggle/lc25000_image_groups.csv"
)
CLASS_ORDER = ("colon_aca", "colon_n", "lung_aca", "lung_n", "lung_scc")
EXPECTED_SPLITS = {
    "primary_resized_hash": (17510, 3761, 3729),
    "stricter_average_hash": (17480, 3745, 3775),
}
REQUIRED_COLS = {"stem", "filename", "label", "group_id"}
VALID_EXTENSIONS = {".jpeg", ".jpg", ".png", ".bmp", ".tif", ".tiff"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_annotation(csv_path):
    annotation = pd.read_csv(csv_path, dtype={"stem": "string", "filename": "string", "label": "string"})
    missing = REQUIRED_COLS - set(annotation.columns)
    if missing:
        raise ValueError(f"Annotation missing columns: {sorted(missing)}")
    annotation["group_id"] = pd.to_numeric(annotation["group_id"], errors="raise").astype(int)
    annotation["stem"] = annotation["stem"].str.lower()
    annotation["label"] = annotation["label"].str.lower()
    annotation["filename"] = annotation["filename"].str.lower()
    annotation["join_key"] = annotation["label"] + "/" + annotation["stem"]
    if len(annotation) != 25000 or annotation["join_key"].nunique() != 25000:
        raise ValueError(f"Expected 25,000 unique images, found {len(annotation)} rows and "
                         f"{annotation['join_key'].nunique()} unique names")
    if set(annotation["label"]) != set(CLASS_ORDER):
        raise ValueError(f"Unexpected class names in annotation: {sorted(set(annotation['label']))}")
    counts = annotation["label"].value_counts()
    if any(counts[c] != 5000 for c in CLASS_ORDER):
        raise ValueError(f"Unexpected per-class counts: {counts.to_dict()}")
    return annotation


def actual_loader_keys(dataset_root):
    """Match user-project loader: classes in CLASS_ORDER, sorted files in class folder."""
    root = Path(dataset_root)
    if not root.is_dir():
        raise FileNotFoundError(f"LC25000 dataset directory not found: {root}")
    folder_candidates = [p for p in root.rglob("*") if p.is_dir() and p.name.lower() in CLASS_ORDER]
    by_class = {}
    for c in CLASS_ORDER:
        matches = [p for p in folder_candidates if p.name.lower() == c]
        if len(matches) != 1:
            raise ValueError(f"Expected one folder called {c!r}, found {len(matches)}: {matches}")
        by_class[c] = matches[0]
    keys = []
    for c in CLASS_ORDER:
        files = sorted(p for p in by_class[c].iterdir()
                       if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS)
        if len(files) != 5000:
            raise ValueError(f"Expected 5000 image files in {by_class[c]}, found {len(files)}")
        keys.extend(f"{c}/{p.stem.lower()}" for p in files)
    return keys


def canonical_annotation_keys(annotation):
    """Recreate ordering from names only; assumes filenames match dataset."""
    blocks = []
    for c in CLASS_ORDER:
        block = annotation[annotation["label"] == c].sort_values("filename", kind="stable")
        blocks.extend(block["join_key"].tolist())
    return blocks


def ordered_annotation(annotation, dataset_root=None, assume_canonical_order=False):
    if dataset_root is None and not assume_canonical_order:
        raise ValueError("To avoid silently mislabelled indices, supply --dataset-root "
                         "or explicitly opt in with --assume-canonical-order.")
    keys = actual_loader_keys(dataset_root) if dataset_root else canonical_annotation_keys(annotation)
    if len(keys) != 25000 or len(set(keys)) != 25000:
        raise ValueError(f"Loader key mapping is not exactly 25,000 unique keys: {len(keys)}")
    source = pd.DataFrame({"original_index": np.arange(25000), "join_key": keys})
    source = source.merge(annotation.drop(columns=["filename"]), on="join_key",
                          how="left", validate="one_to_one", indicator=True)
    if not (source["_merge"] == "both").all() or source["group_id"].isna().any():
        missing = source[source["_merge"] != "both"]["join_key"].head(8).tolist()
        raise ValueError(f"Image-name matching incomplete; examples {missing}")
    return source.drop(columns=["_merge"])


def read_split(path, n_images=25000):
    with np.load(path, allow_pickle=False) as data:
        if not {"train_idx", "val_idx", "test_idx"}.issubset(data.files):
            raise ValueError(f"Missing train_idx/val_idx/test_idx in {path}: {data.files}")
        idx = {key: np.asarray(data[key]).reshape(-1) for key in
               ("train_idx", "val_idx", "test_idx")}
    all_ids = []
    for key, arr in idx.items():
        if not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(f"{key} must be integer indices: {arr.dtype}")
        if arr.min(initial=0) < 0 or arr.max(initial=-1) >= n_images:
            raise ValueError(f"Out-of-range indices in {key}")
        if len(set(arr.tolist())) != len(arr):
            raise ValueError(f"Repeated index within {key}")
        all_ids.extend(arr.tolist())
    if len(all_ids) != n_images or len(set(all_ids)) != n_images:
        raise ValueError("All three partitions must jointly contain each of 25,000 indices once")
    return idx


def split_sizes(idx):
    return (len(idx["train_idx"]), len(idx["val_idx"]), len(idx["test_idx"]))


def choose_split(repo_root, explicit_file, expected_counts):
    if explicit_file:
        path = Path(explicit_file)
        if not path.is_file():
            raise FileNotFoundError(path)
        idx = read_split(path)
        if split_sizes(idx) != expected_counts:
            raise ValueError(f"{path}: expected {expected_counts}, actual {split_sizes(idx)}")
        return path, idx
    if not repo_root:
        raise ValueError("Pass --repo-root for auto-discovery or provide split .npz files")
    candidates = sorted(set(Path(repo_root).rglob("*.npz")))
    matching = []
    for path in candidates:
        try:
            idx = read_split(path)
            if split_sizes(idx) == expected_counts:
                matching.append((path, idx))
        except (OSError, KeyError, ValueError, EOFError):
            continue
    if not matching:
        raise FileNotFoundError(
            f"No .npz split with expected sizes {expected_counts} under {repo_root}. "
            "Check the repository checkout, or supply an explicit --primary-npz / --near-npz."
        )
    hashes = {sha256(path) for path, _ in matching}
    if len(hashes) != 1:
        raise ValueError(f"Multiple distinct NPZ files match {expected_counts}: "
                         + ", ".join(str(path) for path, _ in matching))
    return matching[0]


def summarize(ordered, idx, protocol):
    labels = np.empty(len(ordered), dtype=object)
    for arr_name, part in (("train_idx", "train"), ("val_idx", "validation"), ("test_idx", "test")):
        labels[idx[arr_name]] = part
    if any(x is None for x in labels):
        raise ValueError("Unassigned partition labels")
    table = ordered[["original_index", "label", "stem", "join_key", "group_id"]].copy()
    table["partition"] = labels
    groups = table.pivot_table(index=["group_id", "label"], columns="partition",
                               values="original_index", aggfunc="count", fill_value=0)
    groups = groups.reindex(columns=["train", "validation", "test"], fill_value=0).reset_index()
    groups["cross_train_test"] = (groups.train > 0) & (groups.test > 0)
    groups["cross_train_validation"] = (groups.train > 0) & (groups.validation > 0)
    groups["cross_validation_test"] = (groups.validation > 0) & (groups.test > 0)
    groups["cross_any"] = (groups[["train", "validation", "test"]] > 0).sum(axis=1) >= 2
    groups["cross_all_three"] = (groups[["train", "validation", "test"]] > 0).all(axis=1)
    groups["cross_train_test_pairs"] = groups.train * groups.test
    groups["cross_train_validation_pairs"] = groups.train * groups.validation
    groups["cross_validation_test_pairs"] = groups.validation * groups.test
    groups["test_images_with_training_tile"] = np.where(groups.train > 0, groups.test, 0)
    groups["test_images_with_development_tile"] = np.where(
        (groups.train > 0) | (groups.validation > 0), groups.test, 0)
    groups["validation_images_with_training_tile"] = np.where(groups.train > 0, groups.validation, 0)
    groups["all_images_in_crossing_tile_groups"] = np.where(
        groups.cross_any, groups.train + groups.validation + groups.test, 0)
    groups["protocol"] = protocol
    for p in ("train", "validation", "test"):
        examples = (table[table.partition == p].groupby("group_id")["join_key"]
                    .agg(lambda s: "; ".join(s.head(3))).to_dict())
        groups[f"example_{p}_names"] = groups["group_id"].map(examples).fillna("")

    def aggregate(df):
        n_test = int(df.test.sum())
        n_val = int(df.validation.sum())
        return {
            "protocol": protocol,
            "class": "ALL" if len(df) == len(groups) else df["label"].iloc[0],
            "train_images": int(df.train.sum()),
            "validation_images": n_val,
            "test_images": n_test,
            "tile_groups": len(df),
            "groups_train_test": int(df.cross_train_test.sum()),
            "groups_train_validation": int(df.cross_train_validation.sum()),
            "groups_validation_test": int(df.cross_validation_test.sum()),
            "groups_any_crossing": int(df.cross_any.sum()),
            "groups_all_three": int(df.cross_all_three.sum()),
            "test_images_with_training_tile": int(df.test_images_with_training_tile.sum()),
            "test_images_with_training_tile_pct": round(100 * df.test_images_with_training_tile.sum() / n_test, 4) if n_test else 0,
            "test_images_with_train_or_validation_tile": int(df.test_images_with_development_tile.sum()),
            "test_images_with_train_or_validation_tile_pct": round(100 * df.test_images_with_development_tile.sum() / n_test, 4) if n_test else 0,
            "validation_images_with_training_tile": int(df.validation_images_with_training_tile.sum()),
            "validation_images_with_training_tile_pct": round(100 * df.validation_images_with_training_tile.sum() / n_val, 4) if n_val else 0,
            "all_images_in_crossing_tile_groups": int(df.all_images_in_crossing_tile_groups.sum()),
            "cross_train_test_image_pairs": int(df.cross_train_test_pairs.sum()),
            "cross_train_validation_image_pairs": int(df.cross_train_validation_pairs.sum()),
            "cross_validation_test_image_pairs": int(df.cross_validation_test_pairs.sum()),
        }
    metrics = [aggregate(groups)]
    metrics.extend(aggregate(part) for _, part in groups.groupby("label", sort=True))
    return pd.DataFrame(metrics), groups


def write_report(output_dir, summaries, files, ordering_mode, annotation_path):
    allrows = pd.concat(summaries, ignore_index=True)
    allrows.to_csv(output_dir / "source_tile_overlap_summary.csv", index=False)
    overall = allrows[allrows["class"] == "ALL"]
    lines = [
        "# LC25000 original-tile overlap audit", "",
        f"Run date (UTC): {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        "", "## Method", "",
        "This audit matches the 25,000 original LC25000 filename stems to the manually",
        "reviewed `group_id` annotations from Batchkala et al. (LC25000-clean). It then",
        "checks whether any source-tile group appears in more than one saved partition.",
        "The test-image exposure denominator is the actual number of test patches.",
        "", f"Index-to-filename mapping: **{ordering_mode}**.",
        "", f"Annotation: `{annotation_path}` (SHA-256 `{sha256(annotation_path)}`).", "",
        "| Protocol | Train | Validation | Test | Tile groups spanning train/test | Test images sharing a tile with train | Test images sharing a tile with train or validation |", 
        "|---|---:|---:|---:|---:|---:|---:|"
    ]
    for _, row in overall.iterrows():
        lines.append(f"| {row.protocol} | {row.train_images:,} | {row.validation_images:,} | "
                     f"{row.test_images:,} | {row.groups_train_test:,} | "
                     f"{row.test_images_with_training_tile:,} ({row.test_images_with_training_tile_pct:.2f}%) | "
                     f"{row.test_images_with_train_or_validation_tile:,} "
                     f"({row.test_images_with_train_or_validation_tile_pct:.2f}%) |")
    lines.extend(["", "## Provenance", ""])
    for protocol, path in files.items():
        lines.append(f"- `{protocol}`: `{path}`; SHA-256 `{sha256(path)}`")
    lines.extend(["", "## Interpretation", "",
                  "- **Nonzero cross-split source-tile overlap**: the reported split does not",
                  "  establish independent original-tile evaluation, even if its hash groups do not overlap.",
                  "- **Zero detected overlap** against this annotation set does not prove",
                  "  independence at patient, slide or institution level.",
                  "- **Existing model accuracies must not be relabelled as tile-disjoint results.**",
                  "  If leakage is detected, create a tile-group-disjoint split and retrain/retest.",
                  "- The annotated set has some uncertainty from semi-automatic clustering",
                  "  and manual review; note this in publication conclusions.",
                  "- The detailed group file records counts and example filenames for each crossing tile group.",
                  ""])
    (output_dir / "source_tile_overlap_report.md").write_text("\n".join(lines), encoding="utf-8")
    manifest = {"date_utc": datetime.now(timezone.utc).isoformat(),
                "annotation_source": ANNOTATIONS_URL,
                "annotation_sha256": sha256(annotation_path),
                "mapping_mode": ordering_mode,
                "source_npz_files": {k:{"path":str(v),"sha256":sha256(v)} for k,v in files.items()}}
    (output_dir / "audit_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return allrows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-root", type=Path, help="Repository directory; auto-finds split .npz files by actual partition sizes")
    ap.add_argument("--annotation-csv", type=Path, help="Path to downloaded LC25000-clean group CSV (auto-download if omitted)")
    ap.add_argument("--primary-npz", type=Path, help="Override primary resized-hash-grouped split .npz")
    ap.add_argument("--near-npz", type=Path, help="Override stricter aHash-grouped split .npz")
    ap.add_argument("--dataset-root", type=Path, help="Actual LC25000 image root; strongest index mapping check")
    ap.add_argument("--assume-canonical-order", action="store_true", help="Reconstruct class/filename order from annotation if image files unavailable")
    ap.add_argument("--output-dir", type=Path, default=Path("source_tile_audit_outputs"))
    args = ap.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    annotation_path = args.annotation_csv or args.output_dir / "lc25000_image_groups.csv"
    if not annotation_path.is_file():
        print(f"Downloading published annotation CSV: {ANNOTATIONS_URL}")
        try:
            urllib.request.urlretrieve(ANNOTATIONS_URL, annotation_path)
        except Exception as e:
            raise RuntimeError(f"Unable to download {ANNOTATIONS_URL}; use --annotation-csv. Detail: {e}") from e
    annotation = read_annotation(annotation_path)
    ordered = ordered_annotation(annotation, args.dataset_root, args.assume_canonical_order)
    print(f"Matched {len(ordered):,} images to {ordered.group_id.nunique():,} annotated source-tile groups")
    ordering_mode = "verified against actual dataset filenames" if args.dataset_root else "INFERRED canonical class/filename order; original image folders not supplied"
    summaries, files = [], {}
    overrides = {"primary_resized_hash": args.primary_npz, "stricter_average_hash": args.near_npz}
    for protocol, sizes in EXPECTED_SPLITS.items():
        path, idx = choose_split(args.repo_root, overrides[protocol], sizes)
        print(f"{protocol}: {path} with {split_sizes(idx)}")
        metrics, groups = summarize(ordered, idx, protocol)
        summaries.append(metrics)
        groups.to_csv(args.output_dir / f"{protocol}_group_details.csv", index=False)
        files[protocol] = path
    report = write_report(args.output_dir, summaries, files, ordering_mode, annotation_path)
    print("\nSOURCE-TILE OVERLAP RESULTS:")
    print(report[report["class"] == "ALL"][["protocol", "groups_train_test", "groups_any_crossing", "test_images_with_training_tile", "test_images_with_training_tile_pct", "test_images_with_train_or_validation_tile_pct"]].to_string(index=False))
    print(f"\nReports saved to: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"AUDIT NOT COMPLETED: {exc}", file=sys.stderr)
        sys.exit(2)
