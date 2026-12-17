# Synthetic demo: run the workflow without the confidential plant data

**The data in this folder are synthetic.** They were generated from the literature priors of the model (Table S2 of the
Supplementary Material; `stage_twin/PRIORS_and_SOURCES.md`). They contain no plant value: no recipe, no measurement, no
specification limit, no vessel geometry and no batch time of the plant. They only illustrate the workflow. The results of the
article come from the plant and pilot batches described in the Supplementary Material, and this demo does not reproduce them.

## Files

| file | content |
|---|---|
| `make_synthetic_batches.py` | Draws one "true" parameter set from the priors of the D_z, PDI, lump and conversion blocks, draws lever settings for 7 pilot and 7 production batches inside the normalized plant ranges of the article, and forward-simulates the properties with the blocks of `stage_twin/stage_twin.py` plus Gaussian noise of the drawn residual SDs (seed 2026). |
| `synthetic_batches.csv` | The 14 synthetic batches (SP1–SP7 pilot, SB1–SB7 production). Levers: ratio to the reference recipe (`_rel`), fraction of the plant range (`_frac`), seed temperature as dT (K) from the reference. Properties: D_z and PDI as ratio to the specification (`_rel_spec`), conversion at the end of the batch in %, pilot lumps as ratio to the coagulum limit. Two production batches have no logged seed-shot time (latent in the fit); their true value is in `true_t_shot_rel_if_latent`. |
| `synthetic_true_parameters.csv` | The drawn parameters, so that the recovery of the calibration can be checked. Same parameter units as the posterior draws of the article (e.g. `d0_rel_spec`, `k_KCl_per_range`). |
| `run_demo.py` | Calibration of the D_z, PDI, lump and conversion blocks, nested leave-one-batch-out prediction against the same-scale mean, and the recipe guide (P that D_z, PDI and X meet the specification) on the 192-recipe grid of `stage_twin/design.py`. |
| `demo_common.py` | The illustrative constants of the demo (all recipe references = 1) and the conversion of the table to the model inputs. |

## Run

```
python make_synthetic_batches.py      # optional: rewrites synthetic_batches.csv (same seed, same file)
python run_demo.py                    # under 1 min with the default 4000 iterations per block; python run_demo.py 20000 for article-length chains
```

Python ≥ 3.10 with numpy and pandas. No file from `config/` or `data/` is needed. Outputs go to `demo_synthetic/out/`:
`demo_posteriors.csv` (posterior summaries next to the true values), `demo_lobo.csv` and `demo_lobo_summary.csv`,
`demo_recipe_guide.csv`. As in the article, D_z and PDI values and their errors are given in specification units.

## What is illustrative

- All recipe references are 1, so the lever values are the model inputs. The plant ranges of KCl and external seed are 1.
- A few physical constants need an absolute scale. The demo uses generic values, not plant values: a size unit with
  D_spec = 100 (so that the literature prior of the external-seed diameter, median 40 nm, has a scale), PDI_spec = 1,
  X_spec = 93 % (illustrative), an illustrative T_ref (only k_d ratios, k_d(T_ref + dT)/k_d(T_ref), enter), an illustrative timing (feed
  start at 0.09 and feed time 0.125 of an illustrative batch time), illustrative power numbers (Po = 5 at both scales) with
  T/D = 2 at both scales, and one DF-shot range unit = 0.25 DF_aq,ref.
- The priors of five intercept-type parameters (p0, p_pilot, l0, l_aq, ln u0) are wide. Their draws were shrunk towards the
  prior centre, and the residual SDs were capped, so that the synthetic batches stay near the specification. The fit uses the
  full priors of `stage_twin.py`.
- Viscosity, T_g, pH and the stripping block are not part of the demo, because they need QC-station data and the mass balance.

The demo shows what the code does and that it runs. It does not show how well the model works on the plant data.
