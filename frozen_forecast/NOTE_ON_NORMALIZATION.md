# Note on the normalized and rounded copies

The forecast for the confirmation batch was pre-registered: its files were frozen on 2026-11-30 at 22:44, before any
confirmation batch was run, and checksummed (SHA-256). Those original, hash-locked files state the recipe, the specification
limits and the batch time in plant units, which are confidential.

Three levels of files exist; only the last is deposited:

- **`posteriors.pkl` — withheld.** It is the original frozen posterior file. Its SHA-256,
  `db3f4f85c17354ad6a00d170e64ab53c13f94dae5c00b82936cb719c0bdfe987`, is the value quoted in the article
  (prefix db3f4f85c17354ad). Its parameters are in plant units (see the table below), from which the confidential
  specification limits and reference recipe could be recovered, so it is not deposited. The plant-unit frozen files and
  their `SHA256SUMS.txt` are held by the authors.
- **Hash-locked forecast files in normalized units — withheld.** These are the normalized copies of the frozen files in full
  precision: `DECISION_RULES.md`, `NOTE_ON_NORMALIZATION.md`, `README.md`, `frozen_prediction.json`,
  `confirmation_predictions.csv` (Table S11) and `posterior_draws_csv/` (all nine blocks, 14 files in all). The numbers are
  the frozen numbers, only expressed in normalized units: recipe levels as ratios to the reference recipe (× ref), seed
  temperature as ΔT (K) from the reference, D_z, PDI, viscosity and lumps as ratios to the product specification (lumps:
  to the coagulum limit); probabilities, Monte Carlo errors, conversion (%), T_g and discharge pH are unchanged. Their
  SHA-256 values are listed in `SHA256SUMS_originals.txt`. They are withheld because, in full precision, the discharge-pH
  predictions of the two recipes together with the pH-block draws (the persulfate fraction ξ in the charge balance of
  block M9) would let the absolute persulfate amount be calculated back from the pH difference between the present and the
  proposed recipe, and the viscosity-block draws (δ in nm, φ_m) together with the viscosity predictions would bound η_spec.
- **Rounded public copies — deposited** in `public_rounded/`, with the same file names:
  - `confirmation_predictions.csv`: D_z, PDI and viscosity (× spec), conversion (%) and T_g (°C) to 2 decimals, discharge
    pH to 1 decimal, P(spec) to 2 decimals. The column `item` "conversion at end of batch" is the frozen conversion at the
    end-of-batch sample.
  - `frozen_prediction.json`: probabilities to 2 decimals, Monte Carlo standard errors to 3 decimals, recipe levels to
    2 decimals.
  - `posterior_draws_csv/`: the blocks Dz_reactor, PDI, PDI_physscale, X_end, lump, strip and Tg, rounded to 3 significant
    digits; they reproduce the posterior summaries of Table S3 to 2 decimals. The draws of the pH block (`pH_AC`) and of
    the viscosity block (`visc`: δ, φ_m) are withheld for the reason above; their summaries are given in Table S3.
  - `DECISION_RULES.md` (in this folder) is the normalized copy of the decision rules; its rules and thresholds are those
    of the frozen file, with a note on the public copies added.

The withheld files are not shared for confidentiality. Their SHA-256 values in `SHA256SUMS_originals.txt` (and the hash of
`posteriors.pkl` above) fix the pre-registered content, so that any later disclosure could be verified byte for byte.
`SHA256SUMS_public.txt` gives the SHA-256 of the public files in this folder; it verifies this deposit, not the originals.

## Parameter units of the posterior draws (CSV) and of posteriors.pkl

| block | CSV column (normalized) | in posteriors.pkl |
|---|---|---|
| Dz_reactor | d0_rel_spec = d0 − ln D_spec | d0 (ln D_z, plant units) |
| Dz_reactor | k_KCl_per_range (per KCl plant range) | k_KCl (per plant unit of KCl) |
| PDI, PDI_physscale | p0_rel_spec = p0 − ln PDI_spec | p0 |
| PDI, PDI_physscale | b_df_per_DFaq_ref (per DF_aq,ref) | b_df (per plant unit) |
| PDI, PDI_physscale | b_seed_per_range | b_seed (already per range) |
| PDI, PDI_physscale | t_shot_B6_rel, t_shot_B12_rel (× t_shot,ref) | latent seed-shot times in plant units |
| lump | l0_rel_spec = l0 − ln (coagulum limit); l_df_per_DFaq_ref; l_feed_per_feed_ref | l0 (ln lump %), l_df, l_feed (plant units) |
| X_end (file X_end.csv) | alpha_per_lumps_spec (% points per coagulum limit); k_c_per_batch_time (cook-out time in units of the batch time) | alpha (per % lumps), k_c (per min); block key of the original run |
| Tg, strip | unchanged | unchanged |
| pH_AC, visc | withheld (summaries in Table S3) | unchanged |

All other columns are dimensionless exponents, offsets or residual SDs and are identical in both forms (up to the rounding
of the public copies). The posterior summaries of Table S3 use the normalized units of the CSV files. `ln_ds` (Dz_reactor)
is the log external-seed diameter in nm, a literature-prior quantity (Table S2), and is unchanged.

The scripts follow the same rule: every table they write for publication gives D_z, PDI, viscosity and lumps (values, errors,
MAE, effects, intervals and tolerances) in specification units, posterior parameters in the units of the CSV files, and
vessel quantities (Reynolds number, power per volume, sizes) only as production/pilot ratios.
