# RSA Pipeline Decision Rules

## Which neural dissimilarity should I use?

Use crossnobis when the design has repeated conditions across independent partitions. In fMRI, partitions are usually runs. Crossnobis is preferred for confirmatory RSA because its expected value is zero when two conditions differ only by noise.

Use correlation distance for exploratory RDM visualization, quick ROI checks, or designs without enough independent partitions.

Use Euclidean distance only when the scale of activity-pattern differences is meaningful and the design/noise properties justify it.

## What is the minimal valid crossnobis design?

Each condition must appear in at least two independent partitions. If a condition appears in only one run, cross-validation over runs cannot estimate an unbiased crossnobis distance for that condition.

## How should model RDMs be compared?

Use Spearman correlation when model distances are ordinal or when the nonlinear mapping between model and brain distances is acceptable.

Use Pearson correlation when model and neural distances are on a comparable interval or ratio scale.

Use Kendall tau-a when categorical model RDMs create many tied ranks and comparison speed is acceptable.

Use regression RSA when multiple model RDMs need to be tested jointly or confounds must be partialed out.

## When do I need a noise ceiling?

Always report a noise ceiling for confirmatory model comparison when possible. If the best model is far below the noise ceiling, the model is incomplete. If the best model reaches the ceiling but the ceiling is low, the data are noisy or underpowered.

## How do I interpret multiple model betas?

In regression RSA, each beta reflects the unique contribution of that model RDM after accounting for other model RDMs in the regression. A semantic beta is not “semantic representation” unless semantic model fit is reliable and not explained by articulatory, acoustic, task, or response confounds included in the model set.
