# data/ (not included)

The scripts in `stage_twin/` read, from `stage_twin/data/`, `X_recipes.csv` (recipes) and `Y_finals.csv`, `Y_QC_stations.csv` (measurements), and
`recipe_constants.json` (fixed recipe amounts of the mass balance). They also need `config/private_constants.json` (reference
recipe, plant ranges, specification limits, batch timing and vessel geometry; template in
`config/private_constants.TEMPLATE.json`). Full recipes, plant records and these constants are proprietary and are not
distributed or shared.

Column conventions expected by the code: `scale` is `pilot` or `prod`; the end-of-batch values are `X_end`, `Dz_end` and
`PDI_end` (other labels can be mapped with `scale_aliases` and `column_aliases` in the private constants file). Recipe
columns are in plant units; the code converts the normalized levels it reports (× ref, fraction of the plant range, ΔT from
the reference seed temperature) with `stage_twin/private_constants.py`.

Anonymized batch-level results are in the Supplementary Material of the article (PDF and the xlsx tables), in normalized
units. To try the workflow without plant data, use the synthetic demo in `demo_synthetic/`.

**Batch codes.** The manuscript, the Supplementary Material and `batch_table/` code the pilot batches PL1–PL7; the code and the private data files keep the codes P1–P7 for the same batches (PLn = Pn).
