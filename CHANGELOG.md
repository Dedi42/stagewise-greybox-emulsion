# Changelog

## 1.1.0 (the submitted manuscript, Computers & Chemical Engineering)

Title and journal of the article updated (article title: "A stage-wise Bayesian grey-box model for few-batch emulsion polymerization: evidence-labelled recipe effects and next-batch selection"); the model is named the stage-wise grey-box model in all text and output labels
(`stage_twin` remains its code name). New `batch_table/` with Table S27 (calibration and blind-test batches in model units).
New `analyses/` with the normalized scripts of the additional analyses (E1–E19) and `stage_twin/v16_model/e16_threshold_priors.py`.
References to the Supplementary Material follow its current numbering. The demo uses illustrative power numbers, so its
synthetic batches were regenerated. Table S27 does not list the radical flux; ρs is computed by the code from ΔT and a private reference temperature. The model, its priors and the frozen forecast (SHA-256 prefix db3f4f85c17354ad) are
unchanged. For confidentiality the full-precision forecast files are withheld (SHA-256 in
`frozen_forecast/SHA256SUMS_originals.txt`) and deposited as rounded copies in `frozen_forecast/public_rounded/`; the pH and
viscosity posterior draws are withheld. Withheld files and plant constants are not shared with anyone (no access on
request); the hashes only fix their content.
