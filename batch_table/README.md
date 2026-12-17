# Table S27: batches in model units

`S27_batch_table_model_units.csv` is Table S27 of the article (sheet `S27_batch_table_model_units` of the Supplementary Tables
xlsx). Rows: pilot batches PL1–PL7 and production batches B6–B12 (calibration), production batches B13–B18 (blind test, run at
the present recipe). In the code and in the private data files the pilot batches keep the codes P1–P7 (PLn = Pn).

Columns:

- recipe variables as ratios to the reference recipe (× ref; reference = production protocol of B12) or as a fraction of the
  plant range (0–1) for external seed and KCl; DF shots as a multiple of the reference fed emulsifier (× DF_aq,ref);
- mean seed ΔT over the early seed stage (K, to 0.1 K), the difference from the reference seed temperature. For B7–B11 it is the
  Arrhenius-equivalent mean of the logged seed-stage profile (the constant ΔT that gives the same mean persulfate
  decomposition rate); for B14–B18 it is the arithmetic mean of the logged values;
- states: emulsifier S_0 × ref, blend time θ_mix relative to the production seed
  stage, cook-out time as a fraction of the batch time, solids at full conversion × ref;
- measured properties: D_z and η as ratios to the specification (× D_z,spec, × η_spec), pilot lumps as a
  multiple of the coagulum limit; X, solids at the end of reaction, T_g and pH absolute.

The radical flux is not listed: ρs is computed by the code from ΔT and a private reference temperature.
Blank ΔT: no temperature log; the seed stage is taken at the reference temperature. Blank seed-shot time: not logged, treated as unknown with its prior.
Absolute recipe amounts, limits and equipment data are proprietary and are not included.
Measured PDI per batch is not listed for confidentiality (normalized values are shown in the figures of the article); Dz and η are rounded to 0.01 of the limit. Seed-shot times are given to 0.01 × ref where the article quotes them and to 0.1 × ref otherwise.
With Table 2 these rows define every fit and test in normalized units except ρs, which also needs the withheld reference temperature, and the measured PDI, which is withheld; the deposited scripts run on the confidential plant-unit files, so the rows allow re-implementation, not direct re-execution.
