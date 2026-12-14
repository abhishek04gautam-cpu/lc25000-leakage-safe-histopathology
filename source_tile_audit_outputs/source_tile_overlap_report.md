# LC25000 original-tile overlap audit

Run date (UTC): 2026-12-14T23:03:36+00:00

## Method

This audit matches the 25,000 original LC25000 filename stems to the manually
reviewed `group_id` annotations from Batchkala et al. (LC25000-clean). It then
checks whether any source-tile group appears in more than one saved partition.
The test-image exposure denominator is the actual number of test patches.

Index-to-filename mapping: **verified against actual dataset filenames**.

Annotation: `source_tile_audit_outputs/lc25000_image_groups.csv` (SHA-256 `2ff9e992f759f265dfc9aa2363de0dfcc8e6559884d8bb02a4c925214fdf7e23`).

| Protocol | Train | Validation | Test | Tile groups spanning train/test | Test images sharing a tile with train | Test images sharing a tile with train or validation |
|---|---:|---:|---:|---:|---:|---:|
| primary_resized_hash | 17,510 | 3,761 | 3,729 | 1,169 | 3,727 (99.95%) | 3,728 (99.97%) |
| stricter_average_hash | 17,480 | 3,745 | 3,775 | 1,156 | 3,772 (99.92%) | 3,772 (99.92%) |

## Provenance

- `primary_resized_hash`: `saved_splits/LC25000_leakage_safe_split.npz`; SHA-256 `6dba2e4232e9af676cffaac2165bb3f1490a1762082a3f998432b364d8ec0577`
- `stricter_average_hash`: `saved_splits/near_duplicate_safe/LC25000_near_duplicate_safe_split.npz`; SHA-256 `a047ee24a83d3189d8fc16a64948ccd3f6142ff4ae0c19027f4acb60d2d33eb9`

## Interpretation

- **Nonzero cross-split source-tile overlap**: the reported split does not
  establish independent original-tile evaluation, even if its hash groups do not overlap.
- **Zero detected overlap** against this annotation set does not prove
  independence at patient, slide or institution level.
- **Existing model accuracies must not be relabelled as tile-disjoint results.**
  If leakage is detected, create a tile-group-disjoint split and retrain/retest.
- The annotated set has some uncertainty from semi-automatic clustering
  and manual review; note this in publication conclusions.
- The detailed group file records counts and example filenames for each crossing tile group.
