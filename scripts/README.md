# Scripts included in this skill

These are lightweight helper scripts, not a complete RSA package.

- `validate_rsa_design.py`: checks condition × run balance before crossnobis RSA.
- `build_model_rdms.py`: builds categorical, identity, and continuous-feature model RDMs from `condition_metadata.tsv`.
- `vectorize_rdms.py`: enforces consistent upper-triangle RDM vectorization.

When Codex uses this skill in a repository, it should generate project-specific scripts following the staged pipeline in `SKILL.md`.


## fROI helper

`build_froi_from_tmap.py` builds subject-specific fROI masks from a GLM localizer t/z map and a binary or labeled parcel mask. It supports top-percent, top-N, and threshold-based voxel selection, and writes a metadata TSV documenting the selection rule and voxel counts.
