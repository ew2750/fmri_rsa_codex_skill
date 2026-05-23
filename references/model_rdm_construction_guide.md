# Model RDM Construction Guide

A model RDM is a theory-driven prediction about which experimental conditions should be similar or dissimilar if a brain region represents a target feature. It should be built before neural RDM comparison and cached for reuse.

## Core questions

1. **What feature do we want to test?**
   - State the representational hypothesis clearly.
   - Example: "semantic identity is represented" means conditions with the same meaning should have smaller distances than conditions with different meanings.

2. **How many cases or levels does the feature have?**
   - Categorical: semantic classes, word/nonword, task rules, response types.
   - Continuous: acoustic duration, pitch, surprisal, frequency, embedding dimensions.
   - Structured: sequence position, syntax tree distance, articulatory features, event role.

3. **How should each case be represented as a vector?**
   - One-hot: mutually exclusive categories.
   - Multi-hot: several binary properties per condition.
   - Continuous vector: graded features.
   - Embedding vector: LLM/acoustic/computational model hidden states.
   - Scalar: one-dimensional values such as surprisal or position.

4. **How does each task condition map to feature cases?**
   - Create a `condition_metadata.tsv` with one row per condition.
   - Include the exact `condition` label used in neural beta/RDM files.
   - Include explicit columns for every model feature.
   - Save the final `condition_order` used for all model and neural RDMs.

## Common model RDM types

### 1. Identity model

Tests whether each condition has a unique pattern.

```python
rdm[i, j] = 0 if condition_i == condition_j else 1
```

### 2. Categorical model

Tests whether neural geometry clusters by category.

```python
rdm[i, j] = 0 if category_i == category_j else 1
```

Examples: semantic category, word/nonword, task rule, response hand.

### 3. Feature-overlap model

Tests whether conditions with more shared features are closer.

```python
similarity = dot(feature_i, feature_j) / max_possible_overlap
rdm[i, j] = 1 - similarity
```

Examples: articulatory place/manner/voicing, phonological features, semantic feature norms.

### 4. Continuous-distance model

Tests graded distance in a quantitative feature space.

```python
rdm = pairwise_distances(feature_matrix, metric="euclidean")
# or metric="correlation", "cosine", "manhattan"
```

Examples: pitch, duration, acoustic envelope statistics, surprisal, frequency, syntax depth.

### 5. Embedding/computational model RDM

Tests whether neural geometry resembles a computational model representation.

```python
features = model_hidden_states[layer]  # condition × hidden_dim
rdm = pairwise_distances(features, metric="cosine")
```

Important choices to document:

- model name and checkpoint
- layer
- token/span alignment
- pooling method
- prompt/input format
- distance metric

### 6. Full-factorial model RDMs

For crossed experimental designs, build one RDM per theoretical factor.

Example: `target`, `distractor`, `rule`, `response`, `congruency`, `target × rule`.

Then fit models jointly when they are correlated:

```python
brain_rdm_vector ~ semantic_rdm + articulatory_rdm + acoustic_rdm
```

The coefficient for a model indicates the unique variance in neural geometry explained by that model, conditional on the others.

## Distance metric selection

Use `hamming` or binary same/different coding for pure categorical hypotheses.
Use `correlation` when vector direction matters more than magnitude.
Use `cosine` for embeddings or hidden states.
Use `euclidean` when absolute feature magnitudes are theoretically meaningful.
Use `rank`-based comparison later when the model predicts ordinal geometry rather than exact distances.

## Validation checklist

- [ ] One row per RSA condition in metadata.
- [ ] No duplicated condition labels unless intentionally collapsed.
- [ ] Model feature columns contain no unexpected missing values.
- [ ] Condition order is explicitly saved.
- [ ] RDM is square, symmetric, diagonal-zero, and finite.
- [ ] RDM vectorization order is shared across all scripts.
- [ ] Model RDM is not accidentally identical to another model RDM.
- [ ] Correlation among model RDMs is checked before regression RSA.
- [ ] The theoretical interpretation of 0 distance and high distance is documented.

## Practical interpretation

A model RDM is not the theory itself. It is an operationalization of the theory. Different encodings of the same theory can lead to different RDMs, and different theories can sometimes produce correlated RDMs. Always inspect model RDM correlations before interpreting neural RSA results.
