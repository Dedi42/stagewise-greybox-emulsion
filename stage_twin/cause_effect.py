"""X -> Y cause-effect map: do(lever = low) vs do(lever = high) on the calibrated grey-box model, other levers at the reference recipe.
Reports the posterior median change, its 90 % interval (posterior of the mean response, no batch noise), P(increase),
and the evidence class of each lever. Also the predictive range and P(meet spec) at the reference recipes.
Lever levels are normalized (x ref, fraction of the plant range, dT in K from T_ref) and converted to plant units with
private_constants.py; low/high are written in the normalized units. Responses, changes and ranges of D_z, PDI, viscosity and
pilot lumps are written in specification units (x D_spec, x PDI_spec, x eta_spec, x coagulum limit); X, solids, T_g, pH absolute."""
import numpy as np, pandas as pd
import stage_twin as st, forward as fw, private_constants as pc
OUT = st.HERE + '/out/'
D, _ = st.load()
B = fw.load_blocks(D=D)
ref_prod = D[D.batch == 'B12'].copy(); pc.set_levers(ref_prod, t_shot_rel=1.0)
ref_pilot = D[D.batch == 'P7'].copy()
# lever: (normalized column, low, high, unit, evidence, applies-to)
LEVERS = [
    ('SP0_rel', 2 / 3, 4 / 3, 'x ref', 'pilot DOE + Smith-Ewart prior', 'both'),
    ('SPaq_rel', 0.4, 1.4, 'x ref', 'plant + pilot DOE', 'both'),
    ('DFaq_rel', 1.0, 2.0, 'x ref', 'pilot DOE', 'both'),
    ('DF_shot_frac', 0.0, 1.0, 'fraction of range', 'plant (2 batches)', 'both'),
    ('t_shot_rel', 4 / 7, 19 / 14, 'x ref', 'plant DCS (5 batches)', 'prod'),
    ('N_seed_rel', 5 / 7, 1.0, 'x ref', 'plant (1 batch) + mixing-time correlation', 'prod'),
    ('dT_seed_mean20_K', -4.0, 0.0, 'K from T_ref', 'Arrhenius k_d (physics only)', 'both'),
    ('seed_ext_frac', 0.0, 1.0, 'fraction of range', 'plant (3 batches) + seed count', 'both'),
    ('KCl_frac', 0.0, 1.0, 'fraction of range', 'plant (2 batches)', 'both'),
    ('feed_rel', 1.0, 7 / 6, 'x ref', 'pilot DOE', 'both'),
    ('water_MO', None, None, 'plant units (private range)', 'mass balance (exact)', 'both'),
]
PROPS = ['Dz_reactor', 'Dz_final', 'PDI', 'X_end', 'lump_pilot', 'SC_end', 'visc_final', 'Tg', 'pH_AC']
rows = []
for ref, lab in [(ref_prod, 'prod'), (ref_pilot, 'pilot')]:
    for col, lo, hi, unit, ev, ap in LEVERS:
        if ap != 'both' and ap != lab: continue
        R = pd.concat([ref, ref], ignore_index=True)
        if col == 'water_MO':
            lo, hi = st.recipe_constants()['water_MO_range']      # proprietary range, data/recipe_constants.json
            R['water_MO'] = [lo, hi]
        else:
            pc.set_levers(R, **{col: np.array([lo, hi])})
        o = fw.simulate(B, R, noise=False, seed=5)
        for p in PROPS:
            if p == 'lump_pilot' and lab != 'pilot': continue
            a = o[p] / pc.spec_unit(p); d = a[:, 1] - a[:, 0]          # D_z, PDI, viscosity, lumps in x spec
            rel = np.median(a[:, 1] / a[:, 0] - 1) * 100 if p not in ('Tg', 'pH_AC') else np.nan
            rows.append(dict(scale=lab, lever=col, low=lo, high=hi, unit=unit, evidence=ev, property=p,
                             y_low=np.median(a[:, 0]), y_high=np.median(a[:, 1]), d_median=np.median(d),
                             d_p05=np.percentile(d, 5), d_p95=np.percentile(d, 95), rel_pct=rel, P_increase=np.mean(d > 0)))
CE = pd.DataFrame(rows); CE.to_csv(OUT + 'cause_effect.csv', index=False)
pd.set_option('display.width', 250)
print(CE[CE.scale == 'prod'].pivot_table(index='lever', columns='property', values='rel_pct').round(1).to_string())
print(CE[CE.scale == 'prod'].pivot_table(index='lever', columns='property', values='P_increase').round(2).to_string())
print(CE[CE.scale == 'pilot'].pivot_table(index='lever', columns='property', values='rel_pct').round(1).to_string())
# predictive ranges and spec probabilities at the reference recipes
pr = []
for ref, lab in [(ref_prod, 'production reference (B12 protocol)'), (ref_pilot, 'pilot reference (P7)')]:
    o = fw.simulate(B, ref, noise=True, seed=9); ps = fw.p_spec(o)
    for p in PROPS + ['water_removed_pct']:
        if p == 'lump_pilot' and 'production' in lab: continue
        q = np.percentile(o[p][:, 0] / pc.spec_unit(p), [5, 50, 95])
        pr.append(dict(reference=lab, property=p, p05=q[0], median=q[1], p95=q[2], P_spec=ps.get(p, [np.nan])[0]))
PR = pd.DataFrame(pr); PR.to_csv(OUT + 'predictive_ranges.csv', index=False); print(PR.round(3).to_string(index=False))
