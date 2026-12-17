"""E19 (additional checks). Read-only use of stage_twin/out/posteriors.pkl (withheld) and out/posteriors_seq.pkl (private).
(1) Decision rules of Table S11b (one batch PDI < 0.53 PDIspec; geometric mean of three batches < 0.67 PDIspec) for the present and
    proposed recipe, frozen (14 batches) and updated (20 batches) posterior, with exactly the procedure of the review-stage trace check
    (sim4 of v15c_public.py, seed 21; three batches = same posterior draw, independent batch residuals, 200 replicates, rng 21).
(2) Priors-only model on the blind batches B13-B18: the prior-only blocks of stage_twin/v13_extra/a1_learning_curve.py (fit_twin(..., seed=77,
    prior_only=True)) with the D_z intercept pinned at the code's reference value as in v13_extra/a0_prior_only_dz.py; the blind rows
    are built as for the external test (B12 protocol, logged seed-shot time, seed temperature and agitation; B13 latent).
    Same metrics as main-text Table 3 (D_z MAPE %, PDI MAE in PDIspec, X MAE in points, 90% coverage); frozen model and same-scale
    mean recomputed as in analyses/e3_blind.py.
(3) Post-hoc Spearman (B14-B18) of frozen predicted PDI median vs measured PDI; B15 and B17 in PDIspec; input check.
All outputs normalized at run time with the private constants (spec values never written). Outputs: analyses/out/e19_*.csv"""
import os, sys, pickle, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from common_analyses import OUT as OUT0, RES as OUT, TW, pc, dT_logged
from v15c_public import st, fw, frozen_blocks, recipe_rows, sim4, items, spec_values
sys.path.insert(0, str(TW / 'v13_extra'))
import common as cm                                              # stage_twin/v13_extra/common.py
DZS, PDIS, _, _ = spec_values(); TSH_REF, T_REF, RPM_REF = pc.ref('t_shot_min'), pc.T_ref_C(), pc.ref('rpm_seed')
pd.set_option('display.width', 250)

# ------------------------------------------------------------------ (1) decision rules
B0, D = frozen_blocks()
E = pd.read_csv(OUT0 / 'external_B13_B18.csv')
ref = D[D.batch == 'B12'].iloc[0]; new = []
for r in E.itertuples():                                   # D2 exactly as sequential_update.py
    x = ref.copy(); x['batch'] = r.B; x['t_shot'] = r.t_shot_logged if np.isfinite(r.t_shot_logged) else np.nan
    x['kd_seed'] = st.kd_ratio(float(dT_logged(r.T_mean20_logged))) if np.isfinite(r.T_mean20_logged) else 1.0
    x['rpm_seed'] = RPM_REF; x['Dz_end'] = r.Dz; x['PDI_end'] = r.PDI; x['X_end'] = r.X; x['lump_pct'] = np.nan; x['Tg'] = np.nan
    new.append(x)
D2 = pd.concat([D, pd.DataFrame(new)], ignore_index=True)
D2['rho_s'] = D2.SP0 * D2.kd_seed; D2['theta'] = [st.theta_mix(s, rr) for s, rr in zip(D2.scale, D2.rpm_seed)]
B1 = fw.load_blocks(path=str(OUT0 / 'posteriors_seq.pkl'), D=D2)
R = recipe_rows(D, [dict(), dict(SP0_rel=4 / 3, SPaq_rel=0.7, tsh_rel=4 / 7)])
GUIDE = pd.read_csv(OUT0 / 'seq_update_guide.csv')
rows = []
for lab, B in (('frozen (14 batches)', B0), ('updated (20 batches)', B1)):
    o = sim4(B, R, seed=21); p = o['PDI'] / PDIS
    a, b, c, v = items(o)
    Rp = fw.prepare(R).reset_index(drop=True); z = B['PDI'].predict(Rp, sigma=False); s = B['PDI'].chain[:, -1][:, None]
    for r1, r2, tag in ((8 / 15, 2 / 3, 'frozen thresholds (8/15 and 2/3 PDIspec)'), (0.53, 0.67, 'rounded 0.53 / 0.67 PDIspec')):
        rng = np.random.default_rng(21); acc = []
        for k in range(200): acc.append((np.exp(z + s * rng.normal(size=(3,) + z.shape).mean(0)) / PDIS < r2).mean(0))
        one = (p < r1).mean(0); three = np.mean(acc, 0); n = p.shape[0]
        for j, rec in enumerate(['present', 'proposed']):
            rows.append(dict(model=lab, thresholds=tag, recipe=rec, P_one_batch_PDI_lt_r1=one[j], MCSE_one=np.sqrt(one[j] * (1 - one[j]) / n),
                             P_geomean3_PDI_lt_r2=three[j], P_PDI_le_spec=b[:, j].mean(), P_all4=(a & b & c & v)[:, j].mean(),
                             PDI_med_xspec=np.median(p[:, j]), PDI_p05_xspec=np.percentile(p[:, j], 5), PDI_p95_xspec=np.percentile(p[:, j], 95), draws=n))
T1 = pd.DataFrame(rows); T1.to_csv(OUT / 'e19_updated_decision_rules.csv', index=False)
print(T1.drop(columns=['thresholds']).round(3).to_string(index=False))
# cross-check against existing outputs (probabilities only)
gu = GUIDE.set_index(['model', 'recipe']).P_all4
print('check P_all4 vs seq_update_guide.csv:',
      [round(gu[(m, rr)], 4) for m in ['14 batches (frozen)', '20 batches (updated)'] for rr in ['present 1.00/1.00/1.00 x ref', 'proposed 1.33/0.70/0.57 x ref']],
      'mine:', T1[T1.thresholds.str.startswith('frozen')].P_all4.round(4).tolist())

# ------------------------------------------------------------------ (2) priors-only on B13-B18
Dc, _ = cm.load_cal()
F = pd.read_csv(OUT0 / 'dcs_seed_features_new.csv')[['shot_duration_min', 'T_mean20', 'rpm_SM']]   # private; rows in E order after B13 (lot codes not used)
F = pd.concat([pd.DataFrame([dict(shot_duration_min=np.nan, T_mean20=np.nan, rpm_SM=RPM_REF)]), F], ignore_index=True)   # B13: no control-system export
assert len(F) == len(E)
Rb = pd.concat([Dc[Dc.batch == 'B12'].copy()] * len(F), ignore_index=True)
Rb['batch'] = list(E.B); Rb['t_shot'] = F.shot_duration_min.values; Rb['dT_seed_mean20'] = dT_logged(F.T_mean20.fillna(T_REF).values); Rb['rpm_seed'] = F.rpm_SM.values
Rb_raw = Rb.drop(columns=['kd_seed']); Rb = fw.prepare(Rb_raw)
# input check (3): blind rows used each batch's logged shot time and seed temperature
inp = pd.DataFrame(dict(batch=E.B, tsh_rel=F.shot_duration_min.values / TSH_REF, dT_seed_K=F.T_mean20.values - T_REF,
                        tsh_equal_S19b=np.isclose(F.shot_duration_min.values, E.t_shot_logged.values, equal_nan=True),
                        T_equal_S19b=np.isclose(F.T_mean20.values, E.T_mean20_logged.values, equal_nan=True),
                        rpm_eq_ref=np.isclose(F.rpm_SM.values, RPM_REF)))
o5 = fw.simulate(B0, Rb_raw, noise=True, seed=5)
for k, ok in (('Dz', 'Dz_reactor'), ('PDI', 'PDI'), ('X', 'X_end')):
    qq = np.percentile(o5[ok], [5, 50, 95], axis=0)
    inp[f'{k}_reproduced'] = np.isclose(qq[0], E[f'{k}_p05']) & np.isclose(qq[1], E[f'{k}_med']) & np.isclose(qq[2], E[f'{k}_p95'])
print(inp.round(3).to_string(index=False))

fits = cm.fit_twin(Dc, 20000, seed=77, prior_only=True)
fits['Dz'].chain[:, 0] = st.DzBlock().x0[0]                # a0: d0 pinned at the code's reference (DzBlock.x0)
Dcp = Dc.copy()
po_cal = cm.predict_twin(fits, Dcp); po_ext = cm.predict_twin(fits, Rb)
# check calibration reproduction against a1 (prior-only rows) and a0 (pinned Dz)
a1 = pd.read_csv(OUT0 / 'v13_extra' / 'a1_learning_curve_pred.csv'); a1 = a1[(a1.model == 'prior-only grey-box model') & (a1.n_train == 13)]
a0 = pd.read_csv(OUT0 / 'v13_extra' / 'a0_prior_only_dz_pinned_pred.csv')   # a0/a1 outputs are in x spec
for k in ['PDI', 'X']:
    m = a1[a1.prop == k].drop_duplicates('batch').set_index('batch').pred.reindex(Dc.batch).values
    print(f'prior-only {k}: max |mine - a1| / scale =', np.nanmax(np.abs(po_cal[k]['med'] / (PDIS if k == 'PDI' else 1.0) - m)).round(5))
a0c = a0.set_index('batch').iloc[:len(Dc)]
print('prior-only Dz: max rel |mine - a0| (cal) =', np.max(np.abs(po_cal['Dz']['med'] / DZS / a0c.pred.values - 1)).round(5))
a0e = a0.iloc[len(Dc):].reset_index(drop=True)
print('prior-only Dz: max rel |mine - a0| (B13-B18, a0 rows use the reference agitation and kd from the logged T) =', np.max(np.abs(po_ext['Dz']['med'] / DZS / a0e.pred.values - 1)).round(5))


def metrics(y, p, lo=None, hi=None):
    out = dict(Dz_MAPE_pct=100 * np.mean(np.abs(p['Dz'] / y['Dz'] - 1)), PDI_MAE_xspec=np.mean(np.abs(p['PDI'] - y['PDI'])) / PDIS,
               X_MAE_points=np.mean(np.abs(p['X'] - y['X'])))
    if lo is not None:
        for k in ['Dz', 'PDI', 'X']: out[f'{k}_cover90'] = np.mean((y[k] >= lo[k]) & (y[k] <= hi[k]))
    return out


ycal = dict(Dz=Dc.Dz_end.values, PDI=Dc.PDI_end.values, X=Dc.X_end.values)
yext = dict(Dz=E.Dz.values, PDI=E.PDI.values, X=E.X.values)
res = []
for setn, yy, idx in (('B13-B18', yext, slice(None)), ('B14-B18', {k: v[1:] for k, v in yext.items()}, slice(1, None))):
    res.append(dict(set=setn, predictor='priors only (d0 pinned)', **metrics(yy, {k: po_ext[k]['med'][idx] for k in yy},
                                                                          {k: po_ext[k]['lo'][idx] for k in yy}, {k: po_ext[k]['hi'][idx] for k in yy})))
    res.append(dict(set=setn, predictor='frozen stage-wise model', **metrics(yy, {k: E[f'{k}_med'].values[idx] for k in yy},
                                                                          {k: E[f'{k}_p05'].values[idx] for k in yy}, {k: E[f'{k}_p95'].values[idx] for k in yy})))
    cal = ['B6', 'B7', 'B8', 'B9', 'B10', 'B11', 'B12']; Di = Dc.set_index('batch')
    mn = dict(Dz=np.exp(np.log(Di.loc[cal, 'Dz_end']).mean()), PDI=Di.loc[cal, 'PDI_end'].mean(), X=Di.loc[cal, 'X_end'].mean())
    res.append(dict(set=setn, predictor='same-scale mean (B6-B12, e3_blind)', **metrics(yy, {k: np.full(len(yy[k]), mn[k]) for k in yy})))
res.append(dict(set='14 calibration batches (prior samples, no held-out fit needed)', predictor='priors only (d0 pinned)',
                **metrics(ycal, {k: po_cal[k]['med'] for k in ycal}, {k: po_cal[k]['lo'] for k in ycal}, {k: po_cal[k]['hi'] for k in ycal})))
T2 = pd.DataFrame(res); T2.to_csv(OUT / 'e19_prioronly_blind.csv', index=False); print(T2.round(3).to_string(index=False))
# per-batch, normalized (for the text)
pb = pd.DataFrame(dict(batch=E.B, Dz_meas_xspec=E.Dz / DZS, Dz_prior_med_xspec=po_ext['Dz']['med'] / DZS, Dz_frozen_med_xspec=E.Dz_med / DZS,
                       PDI_meas_xspec=E.PDI / PDIS, PDI_prior_med_xspec=po_ext['PDI']['med'] / PDIS, PDI_prior_p05_xspec=po_ext['PDI']['lo'] / PDIS,
                       PDI_prior_p95_xspec=po_ext['PDI']['hi'] / PDIS, PDI_frozen_med_xspec=E.PDI_med / PDIS, PDI_frozen_p05_xspec=E.PDI_p05 / PDIS,
                       PDI_frozen_p95_xspec=E.PDI_p95 / PDIS, X_meas=E.X, X_prior_med=po_ext['X']['med'], X_frozen_med=E.X_med))
pb.to_csv(OUT / 'e19_prioronly_blind_perbatch.csv', index=False); print(pb.round(3).to_string(index=False))

# ------------------------------------------------------------------ (3) post-hoc B14-B18
m = E.B != 'B13'
rho, pv = spearmanr(E.PDI_med[m], E.PDI[m]); rho6, pv6 = spearmanr(E.PDI_med, E.PDI)
rp, pp = spearmanr(po_ext['PDI']['med'][m.values], E.PDI[m])
print(f'Spearman frozen PDI median vs measured, B14-B18: rho = {rho:.2f} (p = {pv:.2f}); B13-B18: {rho6:.2f}; priors-only B14-B18: {rp:.2f}')
T3 = pb[pb.batch.isin(['B15', 'B17'])][['batch', 'PDI_meas_xspec', 'PDI_frozen_med_xspec', 'PDI_frozen_p05_xspec', 'PDI_frozen_p95_xspec']].copy()
T3 = pd.concat([T3, pd.DataFrame([dict(batch='Spearman B14-B18 (frozen median vs measured)', PDI_meas_xspec=rho, PDI_frozen_med_xspec=pv),
                                  dict(batch='Spearman B13-B18', PDI_meas_xspec=rho6, PDI_frozen_med_xspec=pv6)])], ignore_index=True)
T3 = pd.concat([T3, inp.drop(columns=['batch']).assign(batch=inp.batch)], ignore_index=True)
T3.to_csv(OUT / 'e19_posthoc_B14_B18.csv', index=False); print(T3.round(3).to_string(index=False))
