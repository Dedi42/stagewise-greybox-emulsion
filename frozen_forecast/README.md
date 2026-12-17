# Frozen forecast (normalized, rounded public copy)

This folder belongs to the article "A stage-wise Bayesian grey-box model for few-batch emulsion polymerization:
evidence-labelled recipe effects and next-batch selection". It holds the forecast for the production-scale
confirmation batch, frozen on 2026-11-30 at 22:44 before any confirmation batch was run. Read `NOTE_ON_NORMALIZATION.md`
first: the hash-locked forecast files are withheld (their SHA-256 values are listed in `SHA256SUMS_originals.txt`), and
the files in `public_rounded/` are rounded copies of them.

## Contents

| file | content |
|---|---|
| (posteriors.pkl, withheld) | Frozen posterior draws of the stage-wise grey-box model, 1400 per block, in plant units. This is the file whose SHA-256 is quoted in the article; it is not deposited and is not shared for confidentiality. It is a Python pickle of a dict that maps each block to a pair of parameter names and a numpy array (plant units). |
| SHA256SUMS_originals.txt | SHA-256 of the hash-locked forecast files in normalized units and full precision (14 files, including the pH and viscosity draws). These files are not shared for confidentiality; the list fixes their content so that any later disclosure could be verified byte for byte. |
| public_rounded/frozen_prediction.json | Time stamp, hash prefix, proposed lever values (× ref, ΔT) and the frozen probabilities [present, proposed], rounded (see below). |
| public_rounded/confirmation_predictions.csv | Frozen predictive 5th, 50th and 95th percentiles and P(spec) for the present and the proposed recipe, with D_z, PDI and viscosity as ratios to the specification, rounded (see below). This is Table S11 of the Supplementary Material. |
| public_rounded/posterior_draws_csv/ | Posterior draws (1400 per block) in the normalized units of Table S3, rounded to 3 significant digits, for the blocks Dz_reactor, PDI, PDI_physscale, X_end, lump, strip and Tg. The draws of the pH block (pH_AC) and of the viscosity block (visc) are withheld. |
| DECISION_RULES.md | Decision rules and measurement protocol (normalized). |
| NOTE_ON_NORMALIZATION.md | What was normalized, rounded and withheld, and how the originals can be verified. |
| SHA256SUMS_public.txt | SHA-256 of every public file in this folder. |

Verify this deposit: `sha256sum -c SHA256SUMS_public.txt`. `SHA256SUMS_originals.txt` verifies the withheld originals, not
the public copies.

## Rounding of the public copies

- D_z, PDI and viscosity (× spec), conversion (%) and T_g (°C): 2 decimals; discharge pH: 1 decimal.
- Probabilities (P(spec), P4, P3 and the decision-rule probabilities): 2 decimals; Monte Carlo standard errors: 3 decimals;
  recipe levels: 2 decimals.
- Posterior draws: 3 significant digits.

The rounded copies give Table S11 and the single-batch probabilities of Table S11b (P(PDI < 0.53 PDI_spec), P4 and P4
without viscosity) at the precision above. The other rows of Table S11b (three-batch criterion, robustness of P4, updated
model) were computed from the withheld files and the scripts in `analyses/`.

## What is not included

No full recipes, recipe constants, plant lot codes or plant records are included; these are proprietary. For confidentiality
the following are also withheld: the full-precision forecast files (hashes in `SHA256SUMS_originals.txt`), the draws of the
pH block and of the viscosity block (see `NOTE_ON_NORMALIZATION.md`) and `posteriors.pkl`. The parameter names and the model
equations are given in the Supplementary Material (Text S1, Tables S2 and S3).

The file frozen_prediction.json also contains docx_sha256. This is the hash of the internal confirmation-batch protocol, which
is confidential and not deposited.
