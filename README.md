# Image-Only Spatial Ambiguity Mapping in Dermoscopic Segmentation

This repository contains the reproducibility materials for the manuscript
"Image-Only Spatial Ambiguity Mapping for Retrospective Multi-Annotation
Prioritization in Dermoscopic Segmentation." The released materials implement
the strict grouped nested out-of-fold analysis and the manuscript figure
generation workflow.

## Scope

The repository contains code, frozen split manifests, compact result tables,
and figure source data. It does not contain dermoscopic images, human masks,
model checkpoints, or copied source-dataset archives. Users must obtain IMA++
and the associated ISIC images independently under their original terms of use.
The IMA++ record is available at https://doi.org/10.5281/zenodo.14201693.

## Repository layout

- `code/scripts/`: split construction, resolution-invariant target construction,
  grouped nested OOF training and analysis, and manuscript figure generation.
- `frozen_manifests/four_way/`: the four-role split, duplicate audit, and
  grouping manifests used before model development.
- `frozen_manifests/grouped_nested_oof/`: the immutable three-fold OOF protocol
  used for the principal analysis.
- `results/`: compact numerical summaries and the formal-run audit.
- `figure_data/`: source tables for the final retrospective-prioritization
  figures, including the exploratory reused-test supplementary figure.
- `environment.yml` and `requirements.txt`: the recorded software environment.

## Restoring large frozen manifests

To remain compatible with file-level upload limits, five large CSV manifests
are released as lossless byte fragments with names ending in `.csv.part-###`.
Before using them, restore the CSV files in place once:

```bash
python code/scripts/79_reassemble_public_manifests.py
```

The script reassembles only complete fragment sets and does not overwrite an
existing CSV unless `--overwrite` is supplied.

## Environment

Create the recorded Conda environment:

```bash
conda env create -f environment.yml
conda activate cmpb-spatial-ambiguity
```

The formal runs used CUDA on an NVIDIA GPU. CPU execution is possible but is
substantially slower. The environment file records a CUDA-enabled PyTorch build;
users who require CPU execution should substitute the matching CPU-only PyTorch
package.

## Reproduction workflow

1. Download IMA++ metadata and masks from the official record, and download the
   corresponding ISIC images under their original licences. Do not redistribute
   those files through this repository.
2. Place the inputs under the repository-relative `data/raw/ima_plus_plus/`
   structure expected by the scripts, or supply the documented path arguments.
3. Inspect `frozen_manifests/four_way/` and confirm that the leakage audit is
   passing. The historically opened test role is not part of the principal OOF
   comparison.
4. Construct rater-adjusted targets with
   `code/scripts/60_build_resolution_invariant_rater_adjusted_targets.py`.
5. Recreate the immutable OOF protocol with
   `code/scripts/67_freeze_spatial_ablation_grouped_nested_oof_protocol.py`.
6. Run each outer fold and method using
   `code/scripts/69_train_grouped_nested_oof_ablation.py`; the methods are
   `rater_conditioned_full`, `rater_conditioned_annotator_only`,
   `unconditioned_mc_dropout_segmentation`, and `direct_image_regression`.
7. Aggregate results with `code/scripts/72_analyze_grouped_nested_oof_ablation.py`
   and regenerate publication figures with
   `code/scripts/78_generate_cmpb_prioritization_figures.py`.

The figures use only the frozen outputs of the formal analysis. The supporting
model-selection and historically opened test-role results are retained as
supporting and exploratory evidence, respectively, and are not used for model
selection.

## Reproducibility boundary

The study evaluates retrospective prioritization in the public IMA++ cohort.
It does not establish prospective annotation-cost savings, external
generalizability, or superiority of full rater conditioning over every simpler
baseline. No raw patient data are distributed here.

## Licence

No project-level licence is included in this staging package. Apply the licence
of the destination GitHub repository before making the repository public.
