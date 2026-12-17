# Decision rules of the frozen confirmation forecast (normalized copy)

This is a normalized copy of the decision rules frozen on 2026-11-30 at 22:44, before any confirmation batch was run (see
`NOTE_ON_NORMALIZATION.md`). Recipe levels are given as ratios to the reference recipe (× ref; reference = the present
production protocol), seed temperature as the difference ΔT from the reference seed temperature, and D_z, PDI and viscosity
as ratios to the product specification (D_spec, PDI_spec, η_spec). The model file is `posteriors.pkl` (withheld, plant units), with SHA-256
db3f4f85c17354ad6a00d170e64ab53c13f94dae5c00b82936cb719c0bdfe987.

Note on the public copies. The full-precision forecast files are hash-locked and withheld (SHA-256 in
`SHA256SUMS_originals.txt`); the deposited copies in `public_rounded/` are rounded (properties × spec to 2 decimals, discharge
pH to 1 decimal, probabilities to 2 decimals, posterior draws to 3 significant digits), and the draws of the pH and viscosity
blocks are withheld for confidentiality (see `NOTE_ON_NORMALIZATION.md`). The rules, thresholds and numbers below are those
of the frozen file.

## Confirmation batch

The batch runs at production scale with the proposed recipe change:

- one-shot persulfate initiator 1.33 × ref
- fed persulfate initiator 0.70 × ref
- seed shot 0.57 × ref
- seed-stage agitation 1.00 × ref
- seed start at the reference temperature (ΔT = 0 K)

All other settings follow the present production protocol.

## Frozen predictions

Each value is the median with its 90% predictive band.

| item | median | 90% band |
|---|---|---|
| D_z at discharge | 0.88 D_spec | 0.76–1.02 D_spec |
| PDI at discharge | 0.38 PDI_spec | 0.17–0.75 PDI_spec |
| X at the end of the batch | 97.3% | 94.9–100% (truncated at 100) |

The probability that one batch meets all four items is 0.73 for the proposed recipe and 0.38 for the present recipe, from the
same run. The four items are:

- D_z ≤ D_spec
- PDI ≤ PDI_spec
- X ≥ 95%
- viscosity ≤ η_spec at the mid-window product solids

The limits are inclusive. The Monte Carlo standard error is 0.012–0.013 for 1400 draws (≤ 0.018 at the smallest effective
sample size).

## Primary rules

These rules were fixed before the freeze. They use D_z, PDI and X only. Viscosity is left out because the high end of its
predictive band, where the latex jams, is not physical.

1. **Diagnostic test.** PDI below 0.53 PDI_spec, the 5th percentile of the present-recipe band. The model gives this outcome
   a probability of 0.81 for the proposed recipe and 0.05 for the present recipe.
2. **Falsification.** The forecast is falsified if the measured PDI lies outside its frozen 90% band of 0.17–0.75 PDI_spec.
3. **Miscalibration.** The model is judged miscalibrated if two or more of D_z, PDI and X fall outside their frozen 90% bands.

## Secondary rule

This rule was added after the freeze and after the last external batch was seen, but before any confirmation batch was run.

4. **Replicate criterion.** The geometric mean PDI of three confirmation batches is below 0.67 PDI_spec (model probability 0.97
   against 0.06; Table S11b).

## Measurement protocol

- DLS: dilute, filter and take three readings, following the plant procedure. Report both a filtered and an unfiltered reading.
- Weigh the coagulum after discharge.
- Log the seed-shot time, the seed-stage temperature profile and the agitation speed.
