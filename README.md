# A stage-wise Bayesian grey-box model for few-batch emulsion polymerization: evidence-labelled recipe effects and next-batch selection

*Stage-wise Bayesian grey-box model for few-batch emulsion polymerization: code, frozen forecast and synthetic demo*, version 1.1.0. Companion record of the article
*A stage-wise Bayesian grey-box model for few-batch emulsion polymerization: evidence-labelled recipe effects and next-batch selection* (D. Surahman, S.-S. Yu and Y.-M. Hsieh, National Cheng Kung University; submitted to
*Computers & Chemical Engineering*). Archived release: Zenodo, DOI [(https://doi.org/10.5281/zenodo.25319441)]. Repository: https://github.com/Dedi42/stagewise-greybox-emulsion.

**What the model does.** Nine blocks (M1–M9) link recipe levers to the specification properties (size, PDI, conversion,
solids, viscosity, T_g, pH) through mechanistic states (seed-stage radical flux, emulsifier, blend time, cook-out time).
Each block is a textbook relation with literature priors (`stage_twin/PRIORS_and_SOURCES.md`), calibrated block by block
(cut Bayesian inference, adaptive Metropolis), and every lever effect is tagged by its evidence: production, pilot, both or
theory only. `stage_twin` is the code name of the stage-wise grey-box model.
The methods, equations, priors, posteriors and validation are documented in the Supplementary Material of the article
(xlsx tables).

| Folder | Content |
|---|---|
| `frozen_forecast/` | Forecast for the next production batch (called the confirmation batch in the frozen files), frozen 2026-11-30 22:44 before any such batch was run. The hash-locked forecast files are withheld for confidentiality and their SHA-256 values are listed in `SHA256SUMS_originals.txt` (the frozen posterior file `posteriors.pkl`, SHA-256 prefix db3f4f85c17354ad as quoted in the article, is in plant units and also withheld). Deposited: rounded public copies in `public_rounded/` (`frozen_prediction.json`, `confirmation_predictions.csv` = Table S11, and the posterior draws of the size, PDI, conversion, lump, stripping and T_g blocks; the pH and viscosity draws are withheld), `DECISION_RULES.md`, `NOTE_ON_NORMALIZATION.md`, `SHA256SUMS_public.txt` |
| `stage_twin/` | Calibration (`run_fit.py`), nested leave-one-batch-out validation (`evaluate.py`), prior sensitivity, benchmark against generic predictors, direction test, cause–effect map, recipe guide, global sensitivity, emulators, external test and sequential update; `v13_extra/` holds the review-stage checks (learning curve, pilot-to-plant transfer, forecast robustness, external calibration, permutation test); `v16_model/e16_threshold_priors.py` the direction score at the replicate-based PDI threshold. `private_constants.py` is the single loader of the confidential plant constants. |
| `analyses/` | The additional analyses (E1–E19) of the article (soft sensor, hybrids, synthetic data, noise ceiling, information gain, known-truth tests, ablation, campaign simulations, Bayesian optimization, decision rules), normalized; `analyses/README.md` maps each script to the section, table or figure of the article |
| `config/` | `private_constants.TEMPLATE.json`: the keys of the confidential constants file (values null) |
| `demo_synthetic/` | Synthetic batches drawn from the literature priors and a script that runs calibration, leave-one-batch-out validation and the recipe guide on them without any confidential file (`README_demo.md`) |
| `batch_table/` | Table S27 of the article: the 14 calibration batches (PL1–PL7, B6–B12) and the 6 blind-test batches (B13–B18) in model units (recipe variables × ref or as a fraction of the plant range, DF shots × DF_aq,ref, mean seed ΔT over the early seed stage (K), states S_0, θ_mix, cook-out time and solids at full conversion, and the measured properties, with D_z and η × spec and lumps × coagulum limit; measured PDI withheld); ρs is computed by the code from ΔT and a private reference temperature. With Table 2 these rows define every fit and test in normalized units except ρs, which also needs the withheld reference temperature, and the measured PDI, which is withheld; the deposited scripts run on the confidential plant-unit files, so the rows allow re-implementation, not direct re-execution. |
| `data/` | Empty: recipes and plant records are proprietary (see `data/README.md`) |

**Normalized units.** As in the article, recipe levels are ratios to the reference recipe (× ref; the production protocol
of B12), fractions of the plant range (0–1) for KCl, external seed and, in the code, DF shots (Table S27 gives the DF shots
as multiples of the reference fed emulsifier, × DF_aq,ref), and seed temperatures are differences ΔT (K) from the reference seed temperature (in Table S27 the mean seed
ΔT over the early seed stage: Arrhenius-equivalent for B7–B11, arithmetic mean for B14–B18); D_z, PDI and viscosity are
ratios to the product specification and lumps multiples of the coagulum limit. Errors,
MAE, effects, intervals and tolerances of these four properties are also given in specification units, never in absolute
units, and vessel quantities (Reynolds number, power per volume, sizes) only as production/pilot ratios. Batch codes are
anonymized (B, production; PL, pilot, coded P in the code). Measured PDI per batch is not listed for confidentiality (normalized values are shown in the figures of the article); Dz and η are rounded to 0.01 of the limit.

**Verify the forecast.** `cd frozen_forecast && sha256sum -c SHA256SUMS_public.txt` verifies the deposited public files.
These are rounded copies (properties × spec to 2 decimals, discharge pH to 1 decimal, probabilities to 2 decimals, posterior
draws to 3 significant digits) of the hash-locked forecast files, which are withheld; `SHA256SUMS_originals.txt` lists the
SHA-256 of those originals. The originals (and the plant-unit file `posteriors.pkl`) are not shared for confidentiality;
their hashes fix the pre-registered content so that any later disclosure could be verified byte for byte
(`frozen_forecast/NOTE_ON_NORMALIZATION.md`). No script reads `frozen_forecast/`; the scripts that use the frozen posterior
read the withheld `posteriors.pkl` and check its SHA-256 prefix.

**Running the code.** Python ≥ 3.10 (numpy, pandas, scipy, scikit-learn, matplotlib, openpyxl; PyTorch only for `analyses/e8_synthetic.py`).

- *Without confidential data:* `cd demo_synthetic && python run_demo.py` (about one minute; also runs as `python -I run_demo.py`). The demo data are synthetic and
  illustrate the workflow only; they do not reproduce the results of the article.
- *With the plant data:* the scripts in `stage_twin/` need `stage_twin/data/X_recipes.csv`, `Y_finals.csv`,
  `Y_QC_stations.csv`, `recipe_constants.json` and `config/private_constants.json`, which are proprietary. They document the
  computations and run on any data set with the same columns. Without `config/private_constants.json` they stop with a
  message that names the missing file. The tables they write in `out/` for publication follow the normalized units above
  (`private_constants.spec_unit`, `spec_columns`, `params_public`); the intermediate files `out/lobo_*.csv`,
  `out/visc_set.csv` and `out/posteriors*.pkl` stay in plant units and are private (`out/` is not distributed). The scripts in
  `analyses/` need the same private files (see `analyses/README.md`); their outputs are normalized.

No full recipes, recipe constants, specification limits, vessel dimensions, lot codes or plant records are included.

**License.** Code: MIT (`LICENSE`). Data (frozen forecast files, Table S27 and synthetic demo data): CC BY 4.0. Please cite the article and
the Zenodo record (`CITATION.cff`).

**Batch codes.** The manuscript, the Supplementary Material and `batch_table/` code the pilot batches PL1–PL7; the code and the private data files keep the codes P1–P7 for the same batches (PLn = Pn).
