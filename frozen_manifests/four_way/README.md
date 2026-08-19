# Stage A — grouped four-way split and leakage audit

This directory is the frozen, major-revision split artifact for the IMA++ cohort. It supersedes the legacy IMA++ source train/val/test labels for all future final-model experiments. It does not alter historical pilot outputs.

## Split roles

- `training`: model fitting only.
- `model_selection_validation`: early stopping and architecture/hyperparameter selection only.
- `independent_calibration`: Platt scaling and conformal quantile estimation only.
- `held_out_test`: one-time final evaluation only.

## Grouping and leakage control

Images were allocated as patient/lesion connected components. A component joins any image sharing an available patient ID or lesion ID. Exact file-byte duplicates and high-confidence perceptual near duplicates were also joined before allocation. Rows lacking both patient and lesion metadata use an explicit image-level fallback and are counted in the audit; this limitation must be reported in the manuscript.

The legacy `split_source` field is retained for provenance only and must not be used as a new-model split assignment.

## Oracle disagreement strata

The low/middle/high strata in this stage are derived from the multi-annotator Dice-based inter-annotator segmentation-disagreement target. They are split-construction and retrospective evaluation labels, not test-time model inputs. The legacy normalized boundary-disagreement field is retained only for provenance until the later multi-metric target rebuild is complete.

- Low/middle cut: 0.09632433
- Middle/high cut: 0.20269633

## Split totals

- `training`: 1438 images, 1315 grouping components
- `model_selection_validation`: 359 images, 332 grouping components
- `independent_calibration`: 358 images, 330 grouping components
- `held_out_test`: 239 images, 223 grouping components

## Files

- `ima_four_way_split_manifest.csv`: one row per ready IMA++ image with frozen split, patient/lesion IDs, component ID, oracle targets, and image fingerprints.
- `ima_group_manifest.csv`: grouping-component provenance.
- `ima_image_hashes.csv`: exact-file, canonical-thumbnail, and perceptual image hashes used by the audit.
- `ima_duplicate_pairs.csv`: exact-duplicate and pHash-screen candidate pairs plus merge decision.
- `ima_four_way_split_summary.csv`: counts by split, diagnostic class, and disagreement stratum.
- `ima_cross_split_leakage_audit.csv`: pass/fail audit checks and metadata-coverage limitation.
- `split_design.json`: input hashes, thresholds, seed, split ratios, code hash, and output hash.

## Audit result

All hard leakage checks passed.

## Reproduction

```powershell
C:\Software\Miniconda\python.exe code\scripts\51_build_grouped_four_way_splits.py
```

Frozen with seed `20260723` and ratios `(0.6, 0.15, 0.15, 0.1)`.
