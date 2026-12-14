# LC25000 annotation-disjoint experiment protocol

## Motivation

The 14 December 2026 original-tile audit found 3,727/3,729 (99.9464%) primary-split test images and 3,772/3,775 (99.9205%) stricter-split test images sharing an annotated original tile with training data. These are observed **cross-partition annotation-group overlaps**, not proof of a particular accuracy inflation amount.

## New partitioning approach

Run `research/tile_disjoint/create_tile_disjoint_split.py` with the public LC25000-clean `group_id` annotations and the original 25,000 image files. It checks the original loader's class/lexicographic filename order, builds a table of group IDs, stratifies **whole annotated groups** by tissue class into approximately 70%/15%/15% train/validation/test groups with seed 42, then maps them back to positional image indices. The exact **image** counts can differ from 17,500/3,750/3,750 because groups vary in size.

Validation must confirm all 25,000 indices appear exactly once and zero annotated group IDs cross train, validation, and test. Save the `.npz`, image-group assignment CSV, summary CSV, overlap JSON, and SHA-256 provenance manifest.

## Scope and interpretation

The new split is *LC25000-clean annotation-group-disjoint*. Annotations reflect semi-automatic clustering and manual review, so zero detected overlap does not prove independence of all source images, patient samples, slides or institutions. Do not use models trained on prior LC25000 splits to claim performance on this new test set. Retrain from initialization/ImageNet pretraining using **only the new training partition**, tune on the new validation partition, and evaluate **once** on the new test partition.

Preserve the original hash-grouped experiment and audit for historical comparison; do not overwrite its splits, checkpoints, figures or metrics. Save checkpoints and metrics under separate `results/tile_disjoint/` paths. Exclude the source image dataset and any unapproved third-party material from Git; keep verified checksums of public annotation sources.
