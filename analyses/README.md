# analyses/: scripts of the additional analyses (E1–E19), normalized

These scripts produce the numbers of the additional analyses (E1–E19) in the article (main text Sections 2.5–4.7, Text S4 and Tables
S22–S26 and S28 of the Supplementary Material). They are normalized copies of the scripts that were run: paths are relative
to the package, the recipe grid is stated in normalized levels (one-shot SP 0.67–1.33, fed SP 0.4–1.3, seed shot 0.57–1.14 ×
ref, agitation 0.71 or 1 × ref, ΔT_s −4 or 0 K), and every confidential value (reference recipe, plant ranges, specification
limits, batch time, reference seed temperature, recipe constants) is read at run time from `config/private_constants.json`
through `stage_twin/private_constants.py` (`pc.*`). The numerical procedures are those of the runs reported in the article;
only the units of the written tables changed: D_z, PDI and viscosity values, errors and intervals are written in
specification units (× D_spec, × PDI_spec), recipes in × ref and ΔT, and posterior coefficients in the normalized units of
`frozen_forecast/public_rounded/posterior_draws_csv/` (Table S3).

## What is needed to run them

The scripts reproduce the plant results only with the confidential inputs, which are not distributed:

- `config/private_constants.json` (keys in `config/private_constants.TEMPLATE.json`; e1 and e3 also need
  `inprocess_wp_per_conv`), and the plant data in `stage_twin/data/` (see `data/README.md`);
- the private intermediate files of `stage_twin/out/` (plant units): the frozen posterior `posteriors.pkl` (withheld; the
  scripts check its SHA-256 prefix db3f4f85c17354ad; its draws are given in normalized units, rounded to 3 significant
  digits, in `frozen_forecast/public_rounded/posterior_draws_csv/`, without the pH and viscosity blocks, which are withheld;
  the scripts read `posteriors.pkl` itself, not these public copies), `posteriors_seq.pkl`, `lobo_*.csv` (`run_fit.py`), `bench_ml*.csv`
  (`bench_ml.py`), `design_grid_prod.csv` (`design.py`), `seq_update_guide.csv` (`sequential_update.py`),
  `v13_extra/a0_*` and `a1_*` (`v13_extra/`), and three files of the private preprocessing: `external_B13_B18.csv` (measured
  values and logged seed-stage settings of B13–B18 with their frozen predictions), `dcs_seed_features_new.csv` (seed-stage
  features of B14–B18) and the production in-process file (`$INPROCESS_FILE`, default `inprocess_prod_verified.csv`).

Without them the scripts stop with a message that names the missing file. Outputs go to `analyses/out/` (or `$ANALYSES_OUT`);
`$STAGE_TWIN_OUT` overrides the location of the private intermediate files. Run from this folder, e.g.
`python e9_noise_ceiling_lobo.py 2000`. `e8_synthetic.py` also needs PyTorch.

## Scripts and the items of the article they back

| script | analysis | article item |
|---|---|---|
| `common_analyses.py` | paths, frozen-posterior check, normalized recipe grid, limits | – |
| `e1_softsensor_dz.py` | in-process D_z soft sensor (conserved particle number), LOBO | Table 3 (soft sensor row); Section 4.2; Text S4 |
| `e2_hybrid.py` | parallel and serial hybrids on the folds of Table S10 | Table S22 (upper rows); Table 3 (hybrid rows); Section 4.2 |
| `e3_blind.py` | blind test of B13–B18: frozen model, mid-batch update, ridge, parallel hybrid | Table 3 (B13–B18 columns); Sections 4.2, 4.6 |
| `e4_dz_variants.py` | seven alternative forms of the size submodel M1, nested LOBO and blind | Table S23 (`python e4_dz_variants.py 20000 V0,V1,V2,V3,V4,V5,V6,V7 e4_dz_variants_all.csv`); Section 4.3 |
| `e5_bootstrap.py` | paired bootstrap of the parallel hybrid; replicate share of the D_z variance | Table S22 (bootstrap rows); Section 4.3 |
| `e6_next_batch_design.py` | expected information gain and dSD of P3 on the 192-recipe grid (first estimator) | Text S4 (next-batch design) |
| `e7_prequential.py` | retrospective replay in time order | Figure 9; Section 4.6; Text S4 |
| `e8_synthetic.py` | learners trained with synthetic data (KDE, GAN, prior-predictive, pretrained NN) | Table S26; Section 4.2 |
| `e9_noise_ceiling_lobo.py` | adequacy check: correct-form submodel through the same LOBO refits | Section 4.3 (2000 data sets); Text S4 |
| `e9b_noise_ceiling.py` | adequacy check with replicate scatter and posterior truth | Section 4.3; Text S4 |
| `e10_eig_robust.py` | EIG with independent inner samples, EIG without M1, EVSI, Pareto front | Table S25; Figure S15; Sections 2.5, 4.5 |
| `e10b_crn_evsi.py` | common random numbers for EIG differences; split-sample EVSI with ESS | Table S25; Text S4 |
| `e11_interval_score.py` | interval score, calibrated against priors-only model | Table S24; Section 4.2 |
| `e12_known_truth.py` | known-truth test of the evidence labels, PDI submodel M2 | Section 4.1; Text S4 (`python e12_known_truth.py 200`) |
| `e12b_known_truth_misspec.py` | the same with a misspecified (scale-specific) truth | Section 4.1; Text S4 (`python e12b_known_truth_misspec.py 100`) |
| `e13_corr_heat.py` | P3/P4 with correlated residuals (Gaussian copula); seed-heating excursion (P3, and whether ρ_s leaves its calibrated range; no ρ_s value is written) | Sections 2.5, 4.4; Text S4 |
| `e14_ablation_scale.py` | offsets-only ablation; scale-specific radical-flux slope of PDI | Sections 4.2, 4.4; Text S4 |
| `e15_campaign.py` | five-batch campaign, fixed-order one-variable-at-a-time, pass-or-learn, learning only | Table S28 (pass-or-learn and learning-only rows); Text S4 |
| `e15b_campaign_misspec.py` | the campaign with misspecified plants (`none`, `slope`, `lof`, `both`) | Table S28; Text S4 |
| `e17_campaign_bo.py` | Bayesian optimization without the model, cold and warm start (`none`, `both`) | Section 4.5; Text S4 |
| `e18_campaign_fair.py` | fairer comparators (random and fixed order, model moves first, BO with the model as mean) and weak-effect plants (`none`, `both`, `weak`; optional number of plants, policies and output tag, e.g. `python e18_campaign_fair.py both 600 ovat_plant plant`) | Figure 7; Table S28; Section 4.5 |
| `e19_rules_prioronly.py` | decision rules of the frozen and updated model; priors-only model on B13–B18; post-hoc Spearman B14–B18 (not reported) | Table S11b; Sections 4.4, 4.6; Table 3 (priors-only, B13–B18) |
| `v15c_public.py` | helpers of e19 (four-item simulation identical to `forward.simulate`, recipe rows, items) | – |

`stage_twin/v16_model/e16_threshold_priors.py` (direction scores of the model and of the priors at the replicate-based PDI
threshold; Section 4.1, Table S5) is kept with the model code; it reads `stage_twin/out/direction_prior_pairs.csv` and
updates sheet S5 of the Supplementary Tables workbook given by `$SUPP_TABLES_XLSX`.

Plant batch codes: the article codes the pilot batches PL1–PL7; the code and data files use P1–P7 (PLn = Pn).
