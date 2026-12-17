"""Referee analyses for the external test (B13-B18) and the sequential update:
bias, CRPS against a log-normal climatology fitted to the production calibration batches B6-B12, expected vs observed spec passes,
B13 excluded, within-recipe seed-shot test, and decomposition of P(all four) into its items for the frozen and the updated model.
Bias and CRPS of D_z and PDI on the ln scale; MAE in specification units (x D_spec, x PDI_spec).
Outputs: out/external_scores.json, out/seq_update_items.csv"""
import json, numpy as np, pandas as pd
from scipy.stats import spearmanr, norm
import stage_twin as st, forward as fw, private_constants as pc
OUT = st.HERE + '/out/'
D, _ = st.load()
F = pd.read_csv(OUT + 'dcs_seed_features_new.csv'); F['lot'] = F.lot.replace({'B15_dcs': 'B15'})
F = pd.concat([pd.DataFrame([dict(lot='B13', shot_duration_min=np.nan, T_mean20=np.nan, rpm_SM=pc.ref('rpm_seed'))]), F], ignore_index=True)
X = pd.read_csv(OUT + 'external_new_batches.csv')
ref = D[D.batch == 'B12'].copy()
R = pd.concat([ref] * len(F), ignore_index=True)
R['t_shot'] = F.shot_duration_min.values; R['rpm_seed'] = F.rpm_SM.values
pc.set_levers(R, dT_seed_mean20_K=(F.T_mean20 - pc.T_ref_C()).fillna(0.0).values)   # DCS seed temperature (private file) -> dT
B0 = fw.load_blocks(D=D); o = fw.simulate(B0, R, noise=True, seed=5)
cal = D[D.scale == 'prod']
clim = {'Dz': ('Dz_reactor', np.log(cal.Dz_end.values), True), 'PDI': ('PDI', np.log(cal.PDI_end.values), True), 'X': ('X_end', cal.X_end.values, False)}
meas = {'Dz': X.Dz_reactor_meas.values, 'PDI': X.PDI_meas.values, 'X': X.X_end_meas.values}
def crps_sample(s, y):
    s = np.asarray(s); return float(np.mean(np.abs(s - y)) - 0.5 * np.mean(np.abs(s[:, None] - s[None, :])))
res = {}
rng = np.random.default_rng(1)
for k, (ok, cv, logsc) in clim.items():
    y = meas[k]; S = o[ok]
    tw = np.log(S) if logsc else S; yy = np.log(y) if logsc else y
    sub = rng.choice(len(S), min(len(S), 1000), replace=False)
    crps_tw = [crps_sample(tw[sub, j], yy[j]) for j in range(len(y))]
    cs = rng.normal(cv.mean(), cv.std(ddof=1), 1000)
    crps_cl = [crps_sample(cs, yy[j]) for j in range(len(y))]
    med = np.median(tw, 0)
    res[k] = dict(bias_model=float(np.mean(med - yy)), n_neg=int(np.sum(med - yy < 0)), crps_model=float(np.mean(crps_tw)), crps_climatology=float(np.mean(crps_cl)),
                  crps_model_noB13=float(np.mean(crps_tw[1:])), crps_clim_noB13=float(np.mean(crps_cl[1:])),
                  mae_model_noB13=float(np.mean(np.abs((np.exp(med) if logsc else med)[1:] - y[1:])) / pc.spec_unit(ok)),     # D_z, PDI: x spec
                  mae_mean_noB13=float(np.mean(np.abs((np.exp(cv.mean()) if logsc else cv.mean()) - y[1:])) / pc.spec_unit(ok)),
                  scale='ln' if logsc else 'linear')
pdi_s, x_s, dz_s = pc.spec('PDI'), pc.spec('X_pct'), pc.spec('Dz_nm')
res['PDI']['expected_pass'] = float(np.mean(o['PDI'] <= pdi_s, axis=0).sum()); res['PDI']['observed_pass'] = int(np.sum(meas['PDI'] <= pdi_s))
res['X']['expected_pass'] = float(np.mean(o['X_end'] >= x_s, axis=0).sum()); res['X']['observed_pass'] = int(np.sum(meas['X'] >= x_s))
res['Dz']['expected_pass'] = float(np.mean(o['Dz_reactor'] <= dz_s, axis=0).sum()); res['Dz']['observed_pass'] = int(np.sum(meas['Dz'] <= dz_s))
res['spearman_PDI'] = dict(zip(['r', 'p'], map(float, spearmanr(X.PDI_meas, X.PDI_med)))); res['spearman_Dz'] = dict(zip(['r', 'p'], map(float, spearmanr(X.Dz_reactor_meas, X.Dz_reactor_med))))
s5 = X[X.lot != 'B13']
res['tshot_test_B14_B18'] = dict(spearman_tshot_PDI_meas=float(spearmanr(s5.t_shot, s5.PDI_meas)[0]), slope_meas=float(np.polyfit(np.log(s5.t_shot), np.log(s5.PDI_meas), 1)[0]),
                                 slope_pred=float(np.polyfit(np.log(s5.t_shot), np.log(s5.PDI_med), 1)[0]))
res['coverage_probability_6of6_at_90pct'] = 0.9 ** 6
json.dump(res, open(OUT + 'external_scores.json', 'w'), indent=1); print(json.dumps(res, indent=1))
# decomposition of P(all four) into items, frozen vs updated, same seed
D2 = None
B1 = fw.load_blocks(path=OUT + 'posteriors_seq.pkl', D=D)
Rr = pd.concat([D[D.batch == 'B12'].copy()] * 2, ignore_index=True)
pc.set_levers(Rr, **{k: np.array([pc.PRESENT[k], pc.PROPOSED[k]]) for k in pc.PRESENT})
rows = []
for lab, BB in (('frozen (14)', B0), ('updated (20)', B1)):
    oo = fw.simulate(BB, Rr, noise=True, seed=21); n = min(len(oo[k]) for k in ['Dz_reactor', 'PDI', 'X_end', 'visc_final'])
    for j, rec in enumerate(['present', 'proposed']):
        a = oo['Dz_reactor'][:n, j] <= dz_s; b = oo['PDI'][:n, j] <= pdi_s; c = oo['X_end'][:n, j] >= x_s; v = oo['visc_final'][:n, j] <= pc.spec('eta_mPas')
        rows.append(dict(model=lab, recipe=rec, P_Dz=a.mean(), P_PDI=b.mean(), P_X=c.mean(), P_visc=v.mean(), P_all4=(a & b & c & v).mean(), MCSE=np.sqrt((a & b & c & v).mean() * (1 - (a & b & c & v).mean()) / n)))
T = pd.DataFrame(rows); T.to_csv(OUT + 'seq_update_items.csv', index=False); print(T.round(3).to_string(index=False))
