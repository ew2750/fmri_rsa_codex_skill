# fROI construction guide for fMRI RSA

Functional ROIs (fROIs) are subject-specific masks defined from a functional localizer contrast, usually a GLM-based t-statistic map. In RSA, fROIs are useful because the neural RDM is computed from the multivoxel activity pattern inside the selected voxels.

## Core principle

Do not define an fROI using the same signal that will later be tested by RSA unless the analysis is explicitly cross-validated. The safest design is:

```text
independent localizer data -> fROI mask
main experiment beta patterns -> neural RDM inside fROI
model RDMs -> comparison / inference
```

If the localizer and critical task are in the same run/task, use split-half or leave-one-run-out fROI definition:

```text
run A localizer contrast -> fROI -> extract task/RSA patterns from run B
run B localizer contrast -> fROI -> extract task/RSA patterns from run A
average RSA estimates across folds
```

## When to build an fROI

Build an fROI before neural RDM estimation when the scientific question targets a functionally defined population, for example:

- language network: sentences > nonwords, sentences > degraded speech / false fonts
- multiple-demand network: hard > easy working memory / cognitive control
- auditory cortex: sound > silence, speech > baseline
- visual category regions: faces > objects, objects > scrambled objects
- motor/speech production regions: production > rest or production > perception

Use anatomical ROIs instead when the hypothesis is explicitly anatomical or when no validated localizer exists.

Use whole-brain searchlight instead when the goal is discovery mapping rather than testing a known functional system.

## Standard group-constrained subject-specific fROI recipe

1. Define a localizer contrast that targets the process of interest.
   - Example language contrast: `sentences > nonwords`.
   - Example MD contrast: `hard > easy`.

2. Fit a subject-level localizer GLM.
   - Use localizer events, BOLD runs, confounds, HRF convolution, temporal filtering, and nuisance regressors.
   - Save the contrast t-map or z-map.

3. Choose a constraint mask / parcel.
   - This can be a group-level functional parcel, probabilistic atlas parcel, or anatomical mask.
   - The parcel constrains the search to a plausible region so subject-specific voxel selection is not arbitrary.

4. Intersect localizer map with each parcel.

5. Select the strongest voxels inside each parcel.
   Common choices:
   - top 10% of voxels by localizer t-value
   - fixed top N voxels per parcel, e.g. 50, 100, or 200
   - statistical threshold, e.g. `t > 3`, optionally with a cluster extent threshold

6. Save one binary mask per subject × parcel.

7. Validate mask quality.
   - nonzero voxel count
   - correct image space, shape, and affine
   - expected hemisphere / anatomical location
   - overlap with brain mask
   - visual inspection over anatomical image
   - localizer contrast is positive and robust

8. Use the fROI mask only to extract independent main-task beta patterns for RSA.

## Recommended defaults for RSA

Prefer top-N or top-percent selection over a fixed statistical threshold when you need comparable voxel counts across subjects or regions. Fixed thresholds can produce empty ROIs for low-SNR participants and uneven multivariate dimensionality across fROIs.

For subject-specific fROIs, use:

```yaml
froi:
  localizer_contrast: sentences > nonwords
  parcel_source: group_constrained_language_parcels
  selection: top_percent
  top_percent: 10
  positive_only: true
  independent_data_required: true
```

For searchlight or exploratory analysis, do not build fROIs first unless you are doing restricted searchlight within a functional network mask.

## Avoiding circularity

Bad:

```text
use main RSA condition contrast to select voxels
then test whether those same voxels contain the selected condition contrast / RDM structure
```

Better:

```text
use independent localizer to select voxels
then test RSA model structure in independent task data
```

Acceptable with caution:

```text
within-task split-half localizer/RSA cross-validation
```

Report exactly how independence was achieved.

## fROI outputs to save

For every fROI, save:

- binary mask NIfTI
- localizer contrast name
- localizer runs used
- RSA/task runs used
- parcel source
- selection rule: top percent, top N, or threshold
- number of voxels selected
- threshold value actually used, if any
- subject ID, session ID, space, resolution
- visual QC image
- mask metadata TSV/JSON

## Integration into RSA pipeline

The fROI module should sit before ROI neural RDM computation:

```text
01_build_model_rdms.py
02_estimate_betas.py
03a_fit_localizer_glm.py
03b_build_frois_from_tmaps.py
04_compute_roi_rdms.py
05_compute_searchlight_rdms.py
06_compare_searchlight_rdms.py
```

The ROI RDM script should accept either anatomical ROIs or fROIs. It should not care how the mask was created, but it must check that the mask is in the same space as the beta images.
