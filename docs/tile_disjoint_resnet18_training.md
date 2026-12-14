# ResNet18 training on the LC25000 source-tile-disjoint split

## Verified inputs

- Branch: `research/tile-disjoint-evaluation` (keep working on this branch).
- Original dataset: `~/Datasets/kaggle/lc25000/lung_colon_image_set`.
- Split: `saved_splits/tile_disjoint/LC25000_tile_disjoint_split.npz`.
- Assignments: `results/tile_disjoint/tile_split_assignments.csv`.
- Image counts: train 17,386, validation 3,803, test 3,811.
- Original-tile annotations: 1,246 groups, with zero cross-partition groups.

The runner uses the repository's own `TransferCNN` architecture, standard transforms and
staged-fine-tuning helpers. It **does not** reuse previously trained weights or
checkpoints: `TransferCNN` initializes from ImageNet weights and a new classification head.
It lazy-loads JPEGs rather than materializing all 25,000 images in RAM.

## Install once

Download `train_tile_disjoint_resnet18.py` and `test_tile_disjoint_runner.py`. Copy the first into `research/tile_disjoint/` and the second into `tests/`.
From Terminal in the Git repository:

```bash
cd ~/gitrepos/lc25000-leakage-safe-histopathology
mkdir -p tests
cp ~/Downloads/train_tile_disjoint_resnet18.py research/tile_disjoint/
cp ~/Downloads/test_tile_disjoint_runner.py tests/
source .venv/bin/activate
python -m py_compile research/tile_disjoint/train_tile_disjoint_resnet18.py
python -m unittest discover -s tests -p test_tile_disjoint_runner.py
```

## Preflight (must pass)

```bash
python research/tile_disjoint/train_tile_disjoint_resnet18.py \
  --mode preflight \
  --dataset-root "$HOME/Datasets/kaggle/lc25000/lung_colon_image_set"
```

This verifies filenames, class ordering, all 25,000 indices, the exact
split/assignment correspondence and zero cross-partition annotated tile groups.
It does not train a model or use the test partition for predictions.

## MPS smoke test (run before a full training job)

```bash
python research/tile_disjoint/train_tile_disjoint_resnet18.py \
  --mode smoke \
  --dataset-root "$HOME/Datasets/kaggle/lc25000/lung_colon_image_set" \
  --batch-size 24 --device mps
```

This makes one training update and evaluates one validation batch, then exits
without saving a checkpoint, evaluating test images or changing historical outputs.
The model's ImageNet-pretrained backbone must be available in the Torch cache
(or downloadable). The reported smoke losses **are not experimental results**.

If the smoke test gives an MPS memory error on the 8 GB Mac, rerun with
`--batch-size 8`; document the changed batch size for the paper. Changing the
batch size means the new and prior training settings are not otherwise identical.

## Commit source before training

```bash
git add research/tile_disjoint/train_tile_disjoint_resnet18.py tests/test_tile_disjoint_runner.py docs/tile_disjoint_resnet18_training.md
git diff --cached --check
git commit -m "feat: add isolated source-tile-disjoint ResNet18 runner"
git push
```

## Full training

Run only after preflight, smoke test and code commit. Prefer batch 24 when
feasible to match the original code. This is a *new* model training, not
evaluation of an old checkpoint.

```bash
python research/tile_disjoint/train_tile_disjoint_resnet18.py \
  --mode train \
  --dataset-root "$HOME/Datasets/kaggle/lc25000/lung_colon_image_set" \
  --batch-size 24 --device mps \
  --run-id resnet18_tile_disjoint_seed42_v1
```

If batch 24 is not feasible, use batch 8 and **a different run ID**:

```bash
python research/tile_disjoint/train_tile_disjoint_resnet18.py \
  --mode train \
  --dataset-root "$HOME/Datasets/kaggle/lc25000/lung_colon_image_set" \
  --batch-size 8 --device mps \
  --run-id resnet18_tile_disjoint_seed42_batch8_v1
```

The runner will refuse to overwrite an existing run directory.

## Recovery after an interrupted training run

Run the same command with `--resume`, keeping batch size, epoch limit,
seed, split and run ID unchanged:

```bash
python research/tile_disjoint/train_tile_disjoint_resnet18.py \
  --mode train \
  --dataset-root "$HOME/Datasets/kaggle/lc25000/lung_colon_image_set" \
  --batch-size 24 --device mps \
  --run-id resnet18_tile_disjoint_seed42_v1 --resume
```

It resumes from the last completed epoch's optimizer/scheduler and RNG states.
Recovery from an interrupted epoch restarts that epoch; exact bitwise
reproducibility on MPS is not guaranteed. The script refuses to repeat a run
that already has `final_metrics.json`.

## Outputs and GitHub preservation

All outputs are under `results/tile_disjoint/runs/<run-id>/`:

- `run_configuration.json`, `last_epoch_checkpoint.pt`, `best_model_state_dict.pth`
- `epoch_history.csv`, `loss_curve.png`, `validation_macro_f1_curve.png`
- `test_predictions.csv` with positional original indices and probabilities
- `classification_report.csv`, `confusion_matrix.csv`, `final_metrics.json`
- `result_artifact_checksums.json`

**Checkpoint files can be large.** Commit the lightweight metrics,
predictions, figures and checksums; do not `git add -A` or use ordinary Git for
large model/checkpoint files. Use Git LFS or a separate backup for weights, and
verify that they actually reached that backup before deleting local files.

Example (replace `<run-id>` with the actual name):

```bash
RUN=results/tile_disjoint/runs/resnet18_tile_disjoint_seed42_v1
git add -f "$RUN/run_configuration.json" "$RUN/epoch_history.csv" \
  "$RUN/loss_curve.png" "$RUN/validation_macro_f1_curve.png" \
  "$RUN/test_predictions.csv" "$RUN/classification_report.csv" \
  "$RUN/confusion_matrix.csv" "$RUN/final_metrics.json" \
  "$RUN/result_artifact_checksums.json"
git diff --cached --check
git diff --cached --stat
git commit -m "results: record source-tile-disjoint ResNet18 experiment"
git push
```

Do not make any manuscript accuracy claim until this run completes and its
split hashes, per-class metrics and error counts have been reviewed. The
source-tile labels are not patient, whole-slide or institution identifiers.
