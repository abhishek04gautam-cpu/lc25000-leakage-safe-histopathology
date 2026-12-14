#!/usr/bin/env python3
"""Memory-conscious, source-tile-disjoint LC25000 ResNet18 experiment.

Place at research/tile_disjoint/train_tile_disjoint_resnet18.py in the user's
existing repository. This script imports the repository's TransferCNN model,
training transforms, staged-fine-tuning helpers and configuration. It never
writes to the historical results/ or models/ output filenames.

Usage from repo root:
  python research/tile_disjoint/train_tile_disjoint_resnet18.py \
      --mode preflight --dataset-root "$HOME/Datasets/kaggle/lc25000/lung_colon_image_set"
  python research/tile_disjoint/train_tile_disjoint_resnet18.py \
      --mode train --dataset-root "$HOME/Datasets/kaggle/lc25000/lung_colon_image_set" \
      --run-id resnet18_tile_disjoint_seed42_v1
  python research/tile_disjoint/train_tile_disjoint_resnet18.py \
      --mode train --dataset-root "$HOME/Datasets/kaggle/lc25000/lung_colon_image_set" \
      --run-id resnet18_tile_disjoint_seed42_v1 --resume

Safeguards:
  * Matches every original positional index to a real LC25000 filename and
    the saved source-tile assignment before training.
  * Refuses any annotated tile group spanning train/validation/test.
  * Lazy-loads image files, avoiding a ~3.7 GB X array on an 8 GB Mac.
  * Train-only augmentation; validation used for checkpoint selection;
    test only once, after training.
  * All outputs isolated to results/tile_disjoint/runs/<run-id>/.
  * Saves training history and a resumable last-epoch checkpoint.
  * Reuses original TransferCNN and optimizer/fine-tuning functions.

This is an independent experimental implementation of the existing training
policy, not a claim of bit-for-bit repeatability across devices/runs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from config import (  # noqa: E402
    IMAGE_SIZE,
    IMAGENET_NORMALIZE_MEAN,
    IMAGENET_NORMALIZE_STD,
    LC25000_BATCH_SIZE,
    LC25000_CLASS_FOLDER_MAP,
    RANDOM_STATE,
)
from model import TransferCNN  # noqa: E402
from train import (  # noqa: E402
    compute_class_weights,
    get_eval_transform,
    get_train_transform,
    make_optimizer,
    set_transfer_stage,
    unfreeze_full_model_with_discriminative_lr,
)

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset  # noqa: E402

CLASS_KEYS = tuple(LC25000_CLASS_FOLDER_MAP.keys())
VALID_EXTENSIONS = {".jpeg", ".jpg", ".png", ".bmp", ".tif", ".tiff"}
EXPECTED_TOTAL = 25_000
EXPECTED_SPLIT_SIZES = {"train_idx": 17_386, "val_idx": 3_803, "test_idx": 3_811}
DEFAULT_SPLIT = ROOT / "saved_splits/tile_disjoint/LC25000_tile_disjoint_split.npz"
DEFAULT_ASSIGNMENTS = ROOT / "results/tile_disjoint/tile_split_assignments.csv"
DEFAULT_OUTPUTS = ROOT / "results/tile_disjoint/runs"


def now_utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def file_sha256(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def git_revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def find_paths(root: Path):
    """Use the same class order and per-class lexical sort as the original loader."""
    if not root.is_dir():
        raise FileNotFoundError(f"Original dataset directory not found: {root}")
    folders = {}
    for folder in root.rglob("*"):
        if folder.is_dir() and folder.name.lower() in CLASS_KEYS:
            folders.setdefault(folder.name.lower(), []).append(folder)
    for key in CLASS_KEYS:
        if len(folders.get(key, [])) != 1:
            raise ValueError(f"Expected one folder for {key}: {folders.get(key, [])}")
    paths, labels, keys = [], [], []
    for label, class_key in enumerate(CLASS_KEYS):
        entries = sorted(p for p in folders[class_key][0].iterdir()
                         if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS)
        if len(entries) != 5000:
            raise ValueError(f"Expected 5000 images for {class_key}; found {len(entries)}")
        for path in entries:
            paths.append(path)
            labels.append(label)
            keys.append(f"{class_key}/{path.stem.lower()}")
    if len(keys) != EXPECTED_TOTAL or len(set(keys)) != EXPECTED_TOTAL:
        raise ValueError("Dataset filenames do not uniquely identify 25,000 images")
    return paths, np.asarray(labels, dtype=np.int64), keys


def check_inputs(dataset_root: Path, split_path: Path, assignments_path: Path):
    """Strict preflight: filenames, indices, annotated groups, assignments."""
    paths, labels, keys = find_paths(dataset_root)
    if not split_path.is_file() or not assignments_path.is_file():
        raise FileNotFoundError(f"Missing split or assignment file: {split_path}, {assignments_path}")
    with np.load(split_path, allow_pickle=False) as npz:
        expected_keys = tuple(EXPECTED_SPLIT_SIZES)
        if not all(k in npz for k in expected_keys):
            raise ValueError(f"Split .npz must contain {expected_keys}")
        split = {name: np.asarray(npz[name]).reshape(-1) for name in expected_keys}
    for name, ix in split.items():
        if not np.issubdtype(ix.dtype, np.integer):
            raise ValueError(f"{name} must contain integer indices")
        if len(ix) != EXPECTED_SPLIT_SIZES[name]:
            raise ValueError(f"Unexpected {name} count: {len(ix)}")
    all_idx = np.concatenate(list(split.values()))
    if not np.array_equal(np.sort(all_idx), np.arange(EXPECTED_TOTAL)):
        raise ValueError("Split indices do not cover each of 25,000 images exactly once")

    assignments = pd.read_csv(assignments_path)
    needed = {"original_index", "join_key", "label", "group_id", "partition"}
    if not needed.issubset(assignments.columns):
        raise ValueError(f"Assignments missing columns {sorted(needed - set(assignments))}")
    assignments = assignments.sort_values("original_index").reset_index(drop=True)
    if len(assignments) != EXPECTED_TOTAL or not np.array_equal(
        assignments["original_index"].to_numpy(), np.arange(EXPECTED_TOTAL)
    ):
        raise ValueError("Assignment CSV is not exactly indexed by original_index 0..24999")
    if assignments["join_key"].astype(str).tolist() != keys:
        raise ValueError("Filename/index mapping differs from saved source-tile assignments")
    expected_labels = [CLASS_KEYS[i] for i in labels]
    if assignments["label"].astype(str).tolist() != expected_labels:
        raise ValueError("Class labels differ from saved source-tile assignments")
    if assignments["group_id"].isna().any():
        raise ValueError("Missing source-tile group ID")

    partition = np.empty(EXPECTED_TOTAL, dtype=object)
    for name, tag in (("train_idx", "train"), ("val_idx", "validation"), ("test_idx", "test")):
        partition[split[name]] = tag
    if assignments["partition"].astype(str).tolist() != partition.tolist():
        raise ValueError("Assignment partition labels disagree with saved .npz indices")
    if (assignments.groupby("group_id")["label"].nunique() > 1).any():
        raise ValueError("A source-tile group spans multiple tissue classes")
    overlap = assignments.groupby("group_id")["partition"].nunique()
    if (overlap != 1).any():
        raise ValueError(f"Source-tile overlap detected in {(overlap != 1).sum()} groups")
    if assignments["group_id"].nunique() != 1246:
        raise ValueError("Expected 1,246 annotated original-tile groups")
    details = {
        "dataset_root": str(dataset_root.resolve()),
        "split_path": str(split_path.resolve()),
        "split_sha256": file_sha256(split_path),
        "assignments_path": str(assignments_path.resolve()),
        "assignments_sha256": file_sha256(assignments_path),
        "split_sizes": {k: int(len(v)) for k, v in split.items()},
        "tile_groups": int(assignments["group_id"].nunique()),
        "tile_groups_crossing_partitions": int((overlap > 1).sum()),
        "filenames_verified": EXPECTED_TOTAL,
        "class_order": list(CLASS_KEYS),
    }
    return paths, labels, split, details


class LazyLC25000(Dataset):
    def __init__(self, paths, labels, indices, transform):
        self.paths = [paths[int(i)] for i in indices]
        self.labels = labels[indices]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            image = np.asarray(im.convert("RGB"))
        return self.transform(image), int(self.labels[i])


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def selected_device(choice):
    if choice == "cpu":
        return torch.device("cpu")
    if choice == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS unavailable; pass --device cpu to train on CPU")
        return torch.device("mps")
    if choice == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raise ValueError(choice)


def save_json_atomic(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def save_csv_atomic(path: Path, frame: pd.DataFrame):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def save_torch_atomic(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    os.close(fd)
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def state_cpu(model):
    return {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}


def macro_f1_from_loader(model, loader, criterion, device):
    model.eval()
    losses, truths, preds = [], [], []
    with torch.inference_mode():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            losses.append(float(criterion(logits, y).item()))
            truths.extend(y.cpu().numpy())
            preds.extend(logits.argmax(1).cpu().numpy())
    return float(np.mean(losses)), float(f1_score(truths, preds, average="macro", zero_division=0))


def save_training_plots(history, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    frame = pd.DataFrame(history)
    if frame.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(frame.epoch, frame.train_loss, label="Training loss")
    ax.plot(frame.epoch, frame.val_loss, label="Validation loss")
    ax.set(xlabel="Epoch", ylabel="Cross-entropy loss", title="Source-tile-disjoint ResNet18 loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "loss_curve.png", dpi=200)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(frame.epoch, frame.val_macro_f1, label="Validation macro-F1")
    ax.set(xlabel="Epoch", ylabel="Macro-F1", title="Source-tile-disjoint ResNet18 validation macro-F1")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "validation_macro_f1_curve.png", dpi=200)
    plt.close(fig)


def perform_test(model, loader, test_indices, class_names, device, out):
    model.eval()
    y_true, y_pred, prob_rows = [], [], []
    with torch.inference_mode():
        for x, y in loader:
            x = x.to(device)
            probs = torch.softmax(model(x), dim=1).cpu().numpy()
            prob_rows.extend(probs)
            y_true.extend(y.numpy())
            y_pred.extend(np.argmax(probs, axis=1))
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    y_prob = np.asarray(prob_rows, dtype=float)
    if len(y_true) != len(test_indices):
        raise AssertionError("Test prediction count does not equal test split size")
    if not np.all(y_true == (test_indices // 5000)):
        raise AssertionError("Test row class labels do not match saved indices")
    precision, recall, f1w, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0)
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1w),
        "weighted_precision": float(precision),
        "weighted_recall": float(recall),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "test_samples": int(len(y_true)),
    }
    try:
        metrics["macro_ovr_roc_auc"] = float(roc_auc_score(
            y_true, y_prob, multi_class="ovr", average="macro"))
    except ValueError:
        metrics["macro_ovr_roc_auc"] = None
    prediction_frame = pd.DataFrame({
        "original_index": np.asarray(test_indices, dtype=int),
        "y_true": y_true,
        "y_pred": y_pred,
        "confidence": y_prob.max(axis=1),
    })
    for i, name in enumerate(class_names):
        prediction_frame[f"prob_{CLASS_KEYS[i]}"] = y_prob[:, i]
    save_csv_atomic(out / "test_predictions.csv", prediction_frame)
    class_report = pd.DataFrame(classification_report(
        y_true, y_pred, labels=list(range(5)), target_names=list(class_names),
        zero_division=0, output_dict=True)).transpose()
    class_report.insert(0, "class_or_average", class_report.index)
    save_csv_atomic(out / "classification_report.csv", class_report)
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(5)))
    confusion_frame = pd.DataFrame(matrix, columns=[f"pred_{k}" for k in CLASS_KEYS])
    confusion_frame.insert(0, "true_class", CLASS_KEYS)
    save_csv_atomic(out / "confusion_matrix.csv", confusion_frame)
    return metrics


def get_stage(global_epoch, total_epochs):
    first_stage = min(6, max(1, total_epochs // 3))
    if global_epoch < first_stage:
        return "head", global_epoch
    return "final_block", global_epoch - first_stage


def prepare_optimizer(model, stage, local_epoch):
    set_transfer_stage(model, stage)
    if stage == "final_block" and local_epoch >= 2:
        opt = unfreeze_full_model_with_discriminative_lr(model)
    else:
        opt = make_optimizer(model, stage)
    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2)
        if stage == "final_block" else None
    )
    return opt, scheduler


def do_training(args, paths, labels, split, preflight):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{1,79}", args.run_id):
        raise ValueError("--run-id must be 2–80 letters/digits/underscores/hyphens")
    out = (ROOT / "results/tile_disjoint/runs" / args.run_id)
    if args.resume:
        if (out / "final_metrics.json").exists():
            raise FileExistsError("Final test metrics already exist. Do not repeat test evaluation in the same run.")
        if not (out / "last_epoch_checkpoint.pt").is_file():
            raise FileNotFoundError(f"Cannot resume; missing {out / 'last_epoch_checkpoint.pt'}")
    elif out.exists():
        raise FileExistsError(f"Run directory already exists; refusing to overwrite {out}. "
                              "Use a new --run-id or --resume.")
    seed_everything(args.seed)
    device = selected_device(args.device)
    class_names = list(LC25000_CLASS_FOLDER_MAP.values())
    train_ix, val_ix, test_ix = [split[k] for k in ("train_idx", "val_idx", "test_idx")]
    train_loader = DataLoader(
        LazyLC25000(paths, labels, train_ix, get_train_transform(True, "standard")),
        batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=False)
    val_loader = DataLoader(
        LazyLC25000(paths, labels, val_ix, get_eval_transform()),
        batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=False)
    # The test loader is intentionally constructed only after training.
    model = TransferCNN(num_classes=5, training_mode="staged_finetune")
    model.model_name = "TransferCNN_ResNet18_SourceTileDisjoint"
    model.to(device)
    weights = compute_class_weights(labels[train_ix])
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    config = {
        **preflight,
        "run_id": args.run_id,
        "created_utc": now_utc(),
        "source_revision": git_revision(),
        "model": "TransferCNN(5, staged_finetune)",
        "model_name": model.model_name,
        "batch_size": args.batch_size,
        "max_epochs": args.epochs,
        "seed": args.seed,
        "device": str(device),
        "optimizer": "Existing train.py make_optimizer and staged unfreeze policy",
        "augmentation": "Existing train.py standard train-only augmentation",
        "early_stopping_patience": 8,
        "selection_metric": "validation macro-F1",
        "class_weights": [float(w) for w in weights],
        "image_size": IMAGE_SIZE,
        "imagenet_normalize_mean": IMAGENET_NORMALIZE_MEAN,
        "imagenet_normalize_std": IMAGENET_NORMALIZE_STD,
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
    }
    if args.resume:
        checkpoint = torch.load(out / "last_epoch_checkpoint.pt", map_location="cpu", weights_only=False)
        for key in ("run_id", "split_sha256", "assignments_sha256", "seed", "batch_size", "max_epochs"):
            if checkpoint["configuration"][key] != config[key]:
                raise ValueError(f"Refusing to resume: configuration mismatch in {key}")
        history = checkpoint["history"]
        best_score = float(checkpoint["best_score"])
        best_epoch = int(checkpoint["best_epoch"])
        patience_counter = int(checkpoint["patience_counter"])
        start_epoch = int(checkpoint["completed_epochs"])
        model.load_state_dict(checkpoint["model_state"])
        random.setstate(checkpoint["python_rng"])
        np.random.set_state(checkpoint["numpy_rng"])
        torch.random.set_rng_state(checkpoint["torch_rng"])
        if torch.backends.mps.is_available() and checkpoint.get("mps_rng") is not None:
            torch.mps.set_rng_state(checkpoint["mps_rng"])
        print(f"Resuming run {args.run_id} at epoch {start_epoch + 1}")
    else:
        out.mkdir(parents=True, exist_ok=False)
        save_json_atomic(out / "run_configuration.json", config)
        history, best_score, best_epoch, patience_counter, start_epoch = [], -math.inf, 0, 0, 0
        checkpoint = None

    if patience_counter >= 8:
        start_epoch = args.epochs  # interrupted after early stopping: evaluate saved best only
    print(f"MPS: {torch.backends.mps.is_available()}; selected device: {device}; "
          f"batch size: {args.batch_size}")
    optimizer, scheduler = None, None
    previous_optimizer_type = None
    for epoch in range(start_epoch, args.epochs):
        stage, local_epoch = get_stage(epoch, args.epochs)
        stage_type = (stage, "full" if stage == "final_block" and local_epoch >= 2 else "partial")
        if optimizer is None or stage_type != previous_optimizer_type:
            optimizer, scheduler = prepare_optimizer(model, stage, local_epoch)
            if checkpoint is not None and epoch == start_epoch and \
                    stage_type == tuple(checkpoint["optimizer_stage_type"]):
                optimizer.load_state_dict(checkpoint["optimizer_state"])
                if scheduler is not None and checkpoint["scheduler_state"] is not None:
                    scheduler.load_state_dict(checkpoint["scheduler_state"])
                for state in optimizer.state.values():
                    for k, v in state.items():
                        if torch.is_tensor(v):
                            state[k] = v.to(device)
            previous_optimizer_type = stage_type
        model.train()
        losses = []
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            output = model(x)
            loss = criterion(output, y)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        train_loss = float(np.mean(losses))
        val_loss, val_f1 = macro_f1_from_loader(model, val_loader, criterion, device)
        if scheduler is not None:
            scheduler.step(val_loss)
        if val_f1 > best_score:
            best_score, best_epoch, patience_counter = val_f1, epoch + 1, 0
            save_torch_atomic(out / "best_model_state_dict.pth", state_cpu(model))
        else:
            patience_counter += 1
        entry = {"epoch": epoch + 1, "stage": stage, "train_loss": train_loss,
                 "val_loss": val_loss, "val_macro_f1": val_f1, "best_val_macro_f1": best_score}
        history.append(entry)
        save_csv_atomic(out / "epoch_history.csv", pd.DataFrame(history))
        latest = {
            "completed_epochs": epoch + 1,
            "model_state": state_cpu(model),
            "optimizer_stage_type": stage_type,
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
            "best_score": best_score,
            "best_epoch": best_epoch,
            "patience_counter": patience_counter,
            "history": history,
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "torch_rng": torch.random.get_rng_state(),
            "mps_rng": torch.mps.get_rng_state() if torch.backends.mps.is_available() else None,
            "configuration": config,
        }
        save_torch_atomic(out / "last_epoch_checkpoint.pt", latest)
        print(f"Epoch {epoch + 1}/{args.epochs} [{stage}] train loss {train_loss:.4f} "
              f"val loss {val_loss:.4f} val macro-F1 {val_f1:.4f} "
              f"(best {best_score:.4f} at epoch {best_epoch})", flush=True)
        checkpoint = None
        if patience_counter >= 8:
            print("Validation macro-F1 early stopping reached")
            break
    save_training_plots(history, out)
    model.load_state_dict(torch.load(out / "best_model_state_dict.pth", map_location="cpu", weights_only=True))
    model.to(device)
    test_loader = DataLoader(
        LazyLC25000(paths, labels, test_ix, get_eval_transform()),
        batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=False)
    metrics = perform_test(model, test_loader, test_ix, class_names, device, out)
    metrics.update({"protocol": "LC25000-clean annotated source-tile disjoint",
                    "best_val_macro_f1": float(best_score),
                    "selected_epoch": int(best_epoch),
                    "epochs_run": int(len(history)),
                    "run_id": args.run_id,
                    "split_sha256": preflight["split_sha256"],
                    "completed_utc": now_utc()})
    save_json_atomic(out / "final_metrics.json", metrics)
    artifact_checksums = {
        name: file_sha256(out / name)
        for name in ("best_model_state_dict.pth", "epoch_history.csv", "test_predictions.csv",
                     "classification_report.csv", "confusion_matrix.csv", "final_metrics.json")
    }
    save_json_atomic(out / "result_artifact_checksums.json", artifact_checksums)
    print(json.dumps(metrics, indent=2), flush=True)
    print(f"All experiment outputs saved to {out}")
    return 0


def smoke_test(args, paths, labels, split):
    """One training batch and one validation batch; never touches held-out test."""
    seed_everything(args.seed)
    device = selected_device(args.device)
    train = DataLoader(
        LazyLC25000(paths, labels, split["train_idx"], get_train_transform(True, "standard")),
        batch_size=args.batch_size, shuffle=True, num_workers=0)
    validation = DataLoader(
        LazyLC25000(paths, labels, split["val_idx"], get_eval_transform()),
        batch_size=args.batch_size, shuffle=False, num_workers=0)
    model = TransferCNN(num_classes=5, training_mode="staged_finetune").to(device)
    set_transfer_stage(model, "head")
    optimizer = make_optimizer(model, "head")
    class_weights = torch.tensor(compute_class_weights(labels[split["train_idx"]]),
                                 dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    x, y = next(iter(train))
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = criterion(model(x.to(device)), y.to(device))
    loss.backward()
    optimizer.step()
    model.eval()
    vx, vy = next(iter(validation))
    with torch.inference_mode():
        val_loss = criterion(model(vx.to(device)), vy.to(device))
    print(f"SMOKE TEST PASS: device={device} batch={args.batch_size}, "
          f"train loss={loss.item():.4f}, validation loss={val_loss.item():.4f}")
    print("No test images accessed. No checkpoint or results were written.")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["preflight", "smoke", "train"], default="preflight")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--assignments-file", type=Path, default=DEFAULT_ASSIGNMENTS)
    parser.add_argument("--run-id", default="resnet18_tile_disjoint_seed42_v1")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=LC25000_BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    parser.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    if args.resume and args.mode != "train":
        parser.error("--resume requires --mode train")
    paths, labels, split, preflight = check_inputs(
        args.dataset_root, args.split_file, args.assignments_file)
    print("PREFLIGHT PASS:")
    print(json.dumps(preflight, indent=2))
    if args.mode == "preflight":
        print("No model training was performed; existing files are unchanged.")
        return 0
    if args.mode == "smoke":
        return smoke_test(args, paths, labels, split)
    return do_training(args, paths, labels, split, preflight)


if __name__ == "__main__":
    raise SystemExit(main())
