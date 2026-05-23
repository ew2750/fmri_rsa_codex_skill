# RSA Performance Notes

## Main bottleneck

Searchlight RSA is slow because each local neighborhood requires extracting voxel patterns, computing all pairwise condition distances, and optionally estimating or applying local noise normalization. If model comparison is also inside this loop, every new model forces unnecessary recomputation.

## Required optimization

Separate searchlight RDM computation from model comparison:

1. Compute and cache `n_searchlights × n_pairs` neural RDM vectors.
2. Compare cached vectors to model RDM vectors in a separate fast script.

## Batch-resume pattern

Write one file per subject and batch:

```text
sub-001_batch-0000_searchlight-rdms.npz
sub-001_batch-0001_searchlight-rdms.npz
...
```

Then concatenate only after all batches finish. This prevents losing all progress when one worker dies.

## Joblib worker warnings

If joblib reports that a worker stopped, likely causes include excessive memory copy, memory leak, or too-large batches. Recommended fixes:

- reduce `n_jobs`
- reduce `batch_size`
- memory-map the beta matrix
- avoid passing large NIfTI objects to workers
- return compact float32 RDM vectors, not full Python objects
- write batch outputs incrementally
