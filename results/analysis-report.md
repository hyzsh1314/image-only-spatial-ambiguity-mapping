# Grouped nested out-of-fold ablation analysis

## Design and integrity

The analysis contains 2,155 images in 1,977 frozen groups. Each image appears once as outer test in one of three grouped folds. The previously opened held-out test is excluded. Rater-effect coefficients were re-estimated from outer-training mask pairs only within every fold.

All 12 formal runs passed the prediction-count audit. No run read a manual mask during model inference or used an outer-test target for model selection.

## Case-level OOF results

| Method | Spearman ρ (95% CI) | MAE (95% CI) | High-target AUROC (95% CI) |
|---|---:|---:|---:|
| Direct image regression | 0.372 (0.333–0.410) | 0.168 (0.162–0.173) | 0.687 (0.660–0.712) |
| Rater-conditioned (annotator+tool+skill) | 0.415 (0.379–0.452) | 0.215 (0.208–0.222) | 0.717 (0.693–0.742) |
| Rater-conditioned (annotator only) | 0.431 (0.394–0.467) | 0.275 (0.267–0.283) | 0.722 (0.697–0.746) |
| Unconditioned MC-dropout U-Net | 0.407 (0.372–0.443) | 0.393 (0.385–0.401) | 0.709 (0.685–0.733) |

## Spatial OOF results

| Spatial map | Macro Spearman ρ (95% CI) | Macro AUPRC (95% CI) |
|---|---:|---:|
| Full rater-conditioned variance | 0.337 (0.329–0.346) | 0.469 (0.459–0.479) |
| Full-model mean probability entropy | 0.345 (0.337–0.354) | 0.473 (0.463–0.483) |
| Annotator-only variance | 0.328 (0.320–0.337) | 0.461 (0.452–0.471) |
| MC-dropout variance | 0.339 (0.331–0.347) | 0.467 (0.457–0.476) |

## Interpretation under the frozen claim rule

The highest case-level OOF rank correlation was obtained by **Rater-conditioned (annotator only)** (ρ=0.431).
The highest macro spatial rank correlation was obtained by **Full-model mean probability entropy** (ρ=0.345).
The manuscript must not claim superiority of full rater conditioning unless its paired contrasts against both direct regression and the probabilistic segmentation baseline support that statement. The method should otherwise be presented as a quantitative feasibility framework for spatial ambiguity localization and annotation triage.
