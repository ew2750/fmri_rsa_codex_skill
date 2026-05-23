---
name: fmri-rsa-analysis
summary: Build, debug, and optimize reusable fMRI Representational Similarity Analysis pipelines using rsatoolbox, Nilearn, BIDS/fMRIPrep derivatives, ROI analysis, searchlight analysis, crossnobis RDMs, model RDMs, and statistical inference.
description: Use this skill when the user asks for RSA / Representational Similarity Analysis on neural data, especially fMRI data, including event/design inspection, condition coding, model RDM construction, neural data structure validation, ROI mask construction, neural RDM estimation with rsatoolbox, crossnobis or correlation-distance RDMs, searchlight RSA, RSA model comparison, inference, noise ceilings, or performance debugging. This skill is especially relevant when the user wants reusable scripts, staged caching, parallel searchlight computation, or separation of neural RDM computation from model RDM comparison.
---

# fMRI RSA Analysis Skill

## Core goal
Build reusable, staged fMRI RSA workflows that can be rerun across subjects, ROIs, searchlights, and model RDMs without recomputing expensive intermediate products.

The default design should separate the pipeline into these stages:

1. Inspect events and build a clean condition table.
2. Build and cache model RDMs once.
3. Estimate or load condition-wise neural activity patterns.
4. Build anatomical ROIs or functional ROIs (fROIs) from independent localizer maps.
5. Build and validate ROI/fROI masks.
6. Build neural RDMs for ROIs/fROIs.
7. Build and cache searchlight neural RDM vectors.
8. Compare cached neural RDMs to cached model RDMs.
9. Run subject-level and group-level inference.
10. Save figures, maps, logs, and reproducibility metadata.

## Strong defaults

### Data assumptions
Assume the user has or wants BIDS/fMRIPrep-style fMRI data unless they specify otherwise.

Expected inputs:

- `events.tsv` or equivalent event tables
- preprocessed BOLD images or first-level beta images
- brain mask
- confounds / motion regressors
- optional residual images or residual arrays for noise covariance estimation
- atlas masks, functional masks, or hand-defined ROI masks
- optional localizer GLM t/z maps for subject-specific fROI construction
- optional group-level parcels used to constrain fROI voxel selection
- condition metadata table for model RDM construction

### Activity patterns
For fMRI RSA, prefer condition-wise beta estimates as the RSA input.

Recommended activity-estimation options:

- condition-level GLM betas when each condition has sufficient repetitions
- run-wise condition betas when crossnobis distances are needed
- beta-series / trial-wise betas only when the research question needs trial-level RSA

Always check that every RSA condition appears in more than one independent partition before using crossnobis.

### RDM distance choice
Default to crossnobis / cross-validated squared Mahalanobis distance when:

- each condition appears in multiple independent runs or partitions
- residuals or noise covariance can be estimated
- the user wants interpretable zero-centered dissimilarities
- the design supports cross-validation

Use correlation distance when:

- cross-validation partitions are unavailable
- residual covariance is unreliable
- the goal is exploratory visualization
- the user wants a fast first pass

Use rank-based comparison between brain and model RDMs when model scale is ordinal or when model and neural distances are not expected to be linearly related.

### rsatoolbox conventions
Use Python `rsatoolbox` primitives when possible:

- `rsatoolbox.data.Dataset` for observations × channels activity data
- observation descriptors such as `condition`, `run`, `subject`, `session`, `trial_type`
- channel descriptors such as `voxel_index`, `roi`, or `searchlight_center`
- `rsatoolbox.rdm.calc.calc_rdm` / `calc_rdm_crossnobis` for neural RDMs
- `rsatoolbox.model` for fixed, weighted, or fitted models
- `rsatoolbox.inference.evaluate` for model evaluation when applicable
- `rsatoolbox.vis` for RDM and result visualization

## Non-negotiable pipeline rule
Do not put model RDM loading or model comparison inside the expensive searchlight RDM loop.

Searchlight should be split into two scripts:

1. `compute_searchlight_rdms.py`
   - input: beta patterns, condition labels, run labels, mask, centers/neighbors, residual/noise estimates
   - output: cached neural RDM vectors with shape `n_searchlights × n_pairs`

2. `compare_searchlight_rdms.py`
   - input: cached searchlight RDM vectors and cached model RDM vectors
   - output: model-specific score maps and statistical maps

This separation is required for performance, reproducibility, and easy rerunning of model comparison.

## Recommended project layout

```text
rsa_project/
  config.yaml
  data/
    events/
      sub-*/sub-*_task-*_events.tsv
    condition_metadata.tsv
  derivatives/
    betas/
      sub-*/run-*/condition-*_beta.nii.gz
    residuals/
      sub-*/run-*_residuals.nii.gz
    masks/
      sub-*/brain_mask.nii.gz
      rois/*.nii.gz
    localizers/
      sub-*/sub-*_contrast-*_tmap.nii.gz
      parcels/*.nii.gz
  outputs/
    design_checks/
    model_rdms/
      model_rdms.hdf5
      model_rdm_vectors.npz
    frois/
      sub-*/sub-*_roi-*_froi.nii.gz
      sub-*/sub-*_froi_metadata.tsv
    roi_rdms/
      sub-*_roi-rdm.hdf5
    searchlight_rdms/
      sub-*_searchlight-rdm-vectors.zarr
      sub-*_searchlight-metadata.tsv
    searchlight_scores/
      sub-*_model-*_score.nii.gz
    group_stats/
    figures/
    logs/
  scripts/
    00_check_design.py
    01_build_model_rdms.py
    02_estimate_betas.py
    03a_fit_localizer_glm.py
    03b_build_frois_from_tmaps.py
    03c_make_anatomical_rois.py
    04_compute_roi_rdms.py
    05_compute_searchlight_rdms.py
    06_compare_searchlight_rdms.py
    07_group_inference.py
    08_plot_results.py
```

## Required validation before analysis

Before writing code that computes RDMs, validate:

- condition labels are stable and sorted consistently across events, betas, model RDMs, and neural RDMs
- each model RDM has exactly the same condition order as the neural data
- every condition has enough observations per run/partition
- crossnobis is only used when conditions repeat across independent partitions
- no condition has all-zero, NaN, or missing beta patterns
- ROI/fROI masks are in the same space, shape, and affine as the beta images
- fROIs are defined from independent localizer data, or use split-run cross-validation
- fROI voxel counts are nonzero and comparable enough for the planned analysis
- searchlight centers and neighbors are generated only within the analysis brain mask
- upper-triangle vectorization uses the same ordering everywhere
- model RDMs are generated once, cached, and reloaded by hash/version


## Functional ROI construction before neural RDMs

Sometimes neural RDM construction should begin with a subject-specific functional ROI (fROI). In this workflow, the fROI is a mask derived from a GLM-based localizer t-map or z-map, then used to extract independent main-task beta patterns for RSA.

### fROI decision rule

Use an fROI when the hypothesis concerns a functionally defined population rather than an anatomical parcel. Examples:

- language network: `sentences > nonwords`, `sentences > degraded language`, `speech > acoustically matched control`
- multiple-demand network: `hard > easy`
- face/object/visual category regions: `faces > objects`, `objects > scrambled`
- speech/motor regions: `production > perception`, `articulation > rest`

Do not define an fROI from the same condition contrast or RDM structure that the RSA will test. If the same dataset must be used, implement split-half or leave-one-run-out fROI definition and RSA extraction.

### Recommended fROI workflow

1. Fit a localizer GLM for each subject.
2. Compute the localizer contrast as a t-map or z-map.
3. Intersect the subject-level contrast map with a group-level parcel or anatomical constraint mask.
4. Within each parcel, select voxels using one of:
   - top 10% strongest positive t-values
   - fixed top N strongest voxels
   - explicit threshold, such as `t > 3`, optionally with a cluster threshold
5. Save one binary fROI mask per subject × parcel.
6. Save fROI metadata: contrast, localizer runs, selected voxels, parcel, threshold/selection rule, image space, and independence rule.
7. Use the fROI mask in `04_compute_roi_rdms.py` to extract main-task condition betas and compute a neural RDM.

### Preferred group-constrained subject-specific default

```yaml
froi:
  localizer_contrast: "sentences > nonwords"
  parcel_source: "group_constrained_language_parcels"
  selection: "top_percent"
  top_percent: 10
  positive_only: true
  split_labels: true
  independent_data_required: true
```

### fROI script template

Use `scripts/build_froi_from_tmap.py` to create fROIs from localizer maps:

```bash
python scripts/build_froi_from_tmap.py \
  --stat-map sub-01_task-localizer_sentences_gt_nonwords_t.nii.gz \
  --parcel-mask language_parcels.nii.gz \
  --brain-mask sub-01_brain_mask.nii.gz \
  --strategy top_percent \
  --top-percent 10 \
  --positive-only \
  --split-labels \
  --out-dir outputs/frois/sub-01 \
  --prefix sub-01_langloc
```

### fROI validation checklist

- fROI mask is not empty.
- fROI is in the same space and affine as the beta images.
- selected voxels are inside both the brain mask and the intended parcel.
- localizer contrast is positive in selected voxels.
- fROI definition data are independent from RSA test data.
- if using top-percent selection, record the selected voxel count per parcel.
- if using threshold selection, record the actual threshold and cluster extent rule.
- generate a visual QC image for each fROI over the anatomical image or mean BOLD image.

## Event and model RDM construction

When asked to build model RDMs:

1. Load `condition_metadata.tsv`.
2. Define the condition order explicitly.
3. Build one RDM per theoretical factor.
4. Save both matrix and vector forms.
5. Save model metadata explaining factor definitions.

Common fMRI language / cognitive model RDMs:

- semantic category RDM
- articulatory / phonological RDM
- acoustic RDM
- lexical identity RDM
- word/nonword RDM
- sequence-position RDM
- task-rule RDM
- response/motor RDM
- syntax / structure RDM
- surprisal or embedding-distance RDM
- full-factorial main-effect and interaction RDMs

For categorical RDMs:

```python
rdm[i, j] = 0 if condition_i.factor == condition_j.factor else 1
```

For continuous feature RDMs:

```python
rdm = pairwise_distances(feature_matrix, metric="correlation")
```

For LLM or computational model RDMs:

```python
rdm = pairwise_distances(hidden_state_matrix, metric="cosine")
```

Always diagonal-zero the matrix, symmetrize it, and assert finite values.

## Theory-driven model RDM construction workflow

Model RDM construction is not a generic preprocessing step. It is the point where the researcher turns a theoretical hypothesis into a condition-by-condition geometry. Always treat model RDM construction as a design decision that must be documented.

When the user asks to build a model RDM, start by asking or inferring these four questions:

1. What is the feature we want to test?
   - Examples: semantic category, articulatory similarity, phonological form, acoustic envelope, lexical identity, syntax, task rule, sequence position, motor response, prediction/surprisal, embedding geometry.
   - Translate this into a precise representational claim: "conditions sharing X should be closer than conditions differing in X."

2. How many different cases / levels of this feature exist in the task?
   - For categorical factors, list all discrete levels.
   - For continuous factors, list the dimensions that define the feature space.
   - For computational-model features, define which model, layer, token/span, pooling operation, and input text/stimulus version will be used.

3. How should each case be represented as a vector?
   - One-hot vector for mutually exclusive categories.
   - Multi-hot vector for non-exclusive properties.
   - Continuous feature vector for graded features.
   - Embedding vector for LLM / acoustic / articulatory / visual model features.
   - Scalar vector for one-dimensional quantities such as surprisal or sequence position.
   - Custom vector if theory predicts asymmetric or non-Euclidean relationships, but document the choice.

4. How should each task condition label map onto the feature cases?
   - Build an explicit condition metadata table with one row per RSA condition.
   - Never rely on string matching alone when theory depends on labels.
   - Save the mapping table beside the model RDM.
   - The same `condition_order` must be used for model RDMs, ROI neural RDMs, and searchlight neural RDMs.

### Decision rules for model RDM type

Use a categorical RDM when the hypothesis says only same-versus-different matters:

```python
rdm[i, j] = 0 if label_i == label_j else 1
```

Use a feature-vector RDM when the hypothesis says graded similarity matters:

```python
feature_matrix = metadata[feature_columns].to_numpy(float)
rdm = pairwise_distances(feature_matrix, metric="correlation")
```

Use a computational-model RDM when the hypothesis is derived from another representational system:

```python
feature_matrix = load_model_features(layer=layer, pooling="condition_mean")
rdm = pairwise_distances(feature_matrix, metric="cosine")
```

Use a full-factorial model set when the task crosses multiple factors. Generate one model RDM per main effect and, when theoretically motivated, interaction or conjunction RDMs. Prefer joint regression model comparison when factors are correlated.

### Required outputs for each model RDM

For every model RDM, save:

- full square matrix: `n_conditions × n_conditions`
- upper-triangle vector: `n_pairs`
- condition order
- condition-to-feature mapping table
- feature matrix before distance conversion
- distance metric
- model name and theoretical interpretation
- code/config hash or version
- diagnostic plots

### Required validation checks

Before comparing a model RDM with neural RDMs, assert:

- matrix is square
- matrix shape equals `n_conditions × n_conditions`
- diagonal is zero
- matrix is symmetric unless the analysis explicitly supports directed/asymmetric dissimilarities
- all values are finite
- upper-triangle vector length equals `n_conditions * (n_conditions - 1) / 2`
- model condition order exactly matches neural RDM condition order
- categorical models have expected within-case zeros and between-case ones
- continuous-feature models are not constant, all-zero, or dominated by missing values

### Interpretation rule

Do not interpret a significant model RDM fit as proof that the brain literally uses the chosen feature encoding. Interpret it as evidence that the neural geometry contains variance structured like the theoretical feature geometry. If two models are correlated, use joint regression RSA, variance partitioning, partial correlation, or model comparison to test unique contributions.

## Neural RDM construction with rsatoolbox

The standard pattern is:

```python
import numpy as np
import rsatoolbox
from rsatoolbox.data import Dataset
from rsatoolbox.rdm.calc import calc_rdm_crossnobis, calc_rdm

# measurements: observations × voxels
# obs_condition: length n_observations
# obs_run: length n_observations

dataset = Dataset(
    measurements=measurements,
    obs_descriptors={
        "condition": np.asarray(obs_condition),
        "run": np.asarray(obs_run),
    },
    channel_descriptors={
        "voxel": np.arange(measurements.shape[1]),
    },
)

rdms = calc_rdm_crossnobis(
    dataset,
    descriptor="condition",
    cv_descriptor="run",
    noise=noise_precision_or_covariance,
    remove_mean=True,
)
```

Fallback for exploratory analysis:

```python
rdms = calc_rdm(
    dataset,
    method="correlation",
    descriptor="condition",
)
```

## ROI construction rules

When constructing ROIs:

- Use subject-native functional ROIs when possible for language-network questions.
- Use atlas ROIs for broad exploratory or standardized analyses.
- Resample ROI masks to the beta/reference image with nearest-neighbor interpolation.
- Do not use continuous interpolation for labels or binary masks.
- Remove empty masks after resampling.
- Save both original and resampled masks.
- Log voxel counts before and after resampling.

For hemispheric filtering, compute world coordinates for every voxel in the 3D mask, not just four affine basis points.

Correct logic:

```python
ijk = np.column_stack(np.where(mask_data > 0))
xyz = nib.affines.apply_affine(mask_img.affine, ijk)
left_voxels = ijk[xyz[:, 0] < 0]
```

## Searchlight design

Searchlight computation should return RDM vectors, not immediately model scores.

Recommended cached format:

```text
searchlight_rdm_vectors: float32 array, shape = n_searchlights × n_pairs
centers_ijk: int array, shape = n_searchlights × 3
centers_flat: int array, shape = n_searchlights
neighbors: ragged array or list of voxel-index arrays
condition_order: string array, length = n_conditions
upper_triangle_indices: pair list, length = n_pairs
```

Use parallel batches:

```text
batch_size = 32 to 256 searchlights
n_jobs = min(available_cpus, memory_safe_cpus)
backend = loky or multiprocessing
```

If joblib workers die, reduce `n_jobs`, reduce `batch_size`, save per-batch outputs, and avoid passing huge arrays repeatedly to worker processes.

## Model comparison

For each ROI or searchlight RDM:

1. Load neural RDM vector.
2. Load cached model RDM vectors.
3. Optionally rank-transform or z-score vectors outside the inner loop.
4. Compute simple model fit, partial correlation, or regression betas.
5. Save per-subject model scores.

Useful comparison options:

- Spearman correlation: robust for ordinal model distances
- Pearson correlation: use when distance scale is meaningful
- Kendall tau-a: useful for categorical/tied model RDMs, but slower
- multiple regression RSA: use for full-factorial or confound-controlled models
- cross-validated model fitting: use when model weights are estimated from data

For multiple-regression RSA, vectorize all RDMs with the same upper-triangle index:

```python
Y = neural_rdm_vector
X = np.column_stack([model1_vector, model2_vector, confound_vector])
X = standardize_columns(X)
beta = np.linalg.lstsq(X, Y, rcond=None)[0]
```

Interpretation:

- A model beta is the unique fit of that model after controlling for the other model RDMs.
- A positive semantic beta means neural geometry separates conditions according to semantic distances beyond the other included factors.
- A positive articulatory beta means neural geometry separates conditions according to articulatory/phonological distances beyond the other included factors.
- A region “cares about both” only if both model fits/betas are positive and statistically reliable after correction.

## Inference

Default fMRI inference hierarchy:

1. Subject-level ROI/searchlight scores.
2. Group-level test across subjects.
3. Multiple-comparison correction across ROIs/searchlights/models.

Use:

- one-sample signed-rank or t-test across subjects for model score > 0
- paired tests across subjects for model A > model B
- FDR across ROIs or searchlight voxels for exploratory analyses
- permutation or bootstrap inference when subject count is too small or condition generalization is the target
- noise ceilings to assess whether poor model fit reflects bad model design or noisy data

Do not claim model selectivity from uncorrected maps.

## Performance rules

For slow searchlight RSA:

- pre-load all beta images into a memory-mapped observations × voxels array
- compute model RDM vectors once
- avoid rebuilding `Dataset` objects inside unnecessary nested loops
- avoid loading NIfTI images inside the searchlight loop
- avoid recomputing upper-triangle indices inside the loop
- avoid printing inside every searchlight
- save searchlight RDM batches to disk so failed jobs can resume
- keep residual/noise estimation outside the hot loop when possible
- use `float32` for cached RDM vectors unless precision requires `float64`
- profile on 10, 100, and 1000 searchlights before launching all searchlights

## Expected outputs

Every completed analysis should produce:

- design-check report
- condition order file
- model RDM matrices and figures
- ROI voxel-count report
- ROI neural RDMs
- ROI model-comparison table
- searchlight RDM cache, if searchlight requested
- subject-level score maps
- group-level statistical maps
- corrected-threshold maps
- reproducibility log containing package versions, git commit, config hash, and command line

## Response style for this user

When explaining, be direct and technical. The user prefers concrete code structure, exact file names, and step-by-step debugging logic. For this project, emphasize:

- why a step is needed
- what gets cached
- what shape each object has
- where cross-validation/run labels enter
- how to avoid circularity and repeated computation
- how to interpret semantic vs articulatory model beta weights

