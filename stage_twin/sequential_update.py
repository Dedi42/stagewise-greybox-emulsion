"""Sequential Bayesian update (v10): the D_z, PDI and conversion blocks are recalibrated on the 14 calibration batches plus the six later
production batches B13-B18 (B12 protocol; seed-shot time, seed temperature and agitation from the DCS exports, B13 latent). Reports the
change of the main constants and the updated recipe-guide probabilities for the present and the proposed recipe. The frozen forecast is not
changed. Outputs: out/seq_update_params.csv, out/seq_update_guide.csv, out/posteriors_seq.pkl"""
import numpy as np, pandas as pd, pickle
import stage_twin as st, forward as fw, private_constants as pc
OUT = st.HERE + '/out/'
D, _ = st.load()
E = pd.read_csv(OUT + 'external_B13_B18.csv')
ref = D[D.batch == 'B12'].iloc[0]
new = []
for r in E.itertuples():
    x = ref.copy(); x['batch'] = r.B; x['t_shot'] = r.t_shot_logged if np.isfinite(r.t_shot_logged) else np.nan
    x['kd_seed'] = st.kd_ratio(r.T_mean20_logged - pc.T_ref_C()) if np.isfinite(r.T_mean20_logged) else 1.0
    x['rpm_seed'] = pc.ref('rpm_seed'); x['Dz_end'] = r.Dz; x['PDI_end'] = r.PDI; x['X_end'] = r.X
    x['lump_pct'] = np.nan; x['Tg'] = np.nan
    new.append(x)
D2 = pd.concat([D, pd.DataFrame(new)], ignore_index=True)
D2['rho_s'] = D2.SP0 * D2.kd_seed; D2['theta'] = [st.theta_mix(s, rr) for s, rr in zip(D2.scale, D2.rpm_seed)]
P0 = pickle.load(open(OUT + 'posteriors.pkl', 'rb'))
B0 = fw.load_blocks(D=D)
fits = {}
fits['Dz_reactor'] = st.DzBlock().fit(D2, n=20000, seed=11)
fits['PDI'] = st.PDIBlock(D2, True).fit(D2, n=20000, seed=12)
fits['X_end'] = st.XBlock(lump=B0['lump']).fit(D2, n=20000, seed=13)
P1 = dict(P0); P1.pop(fw.pkl_key(P0, 'X_end'), None)
for k, b in fits.items(): P1[k] = (b.names, b.chain)
pickle.dump(P1, open(OUT + 'posteriors_seq.pkl', 'wb'))
rows = []
for k in fits:
    n0, c0 = P0[fw.pkl_key(P0, k)]; n1, c1 = P1[k]
    for j, nm in enumerate(n1):
        if nm in n0:
            a = np.asarray(c0)[:, list(n0).index(nm)]; b = np.asarray(c1)[:, j]
            rows.append(dict(block=k, param=nm, med_14=np.median(a), p05_14=np.percentile(a, 5), p95_14=np.percentile(a, 95),
                             med_20=np.median(b), p05_20=np.percentile(b, 5), p95_20=np.percentile(b, 95), width_ratio=(np.percentile(b, 95) - np.percentile(b, 5)) / (np.percentile(a, 95) - np.percentile(a, 5))))
T = pc.params_public(pd.DataFrame(rows), loc_cols=('med_14', 'p05_14', 'p95_14', 'med_20', 'p05_20', 'p95_20'))   # normalized, as Table S3
T.to_csv(OUT + 'seq_update_params.csv', index=False)
pd.set_option('display.width', 220); print(T.round(3).to_string(index=False))
# updated recipe guide for present and proposed recipe
B1 = fw.load_blocks(path=OUT + 'posteriors_seq.pkl', D=D2)
R = pd.concat([D[D.batch == 'B12'].copy()] * 3, ignore_index=True)
TWO = dict(pc.PROPOSED, SPaq_rel=1.0)                      # two-lever variant: SP0 and seed shot only
pc.set_levers(R, **{k: np.array([pc.PRESENT[k], pc.PROPOSED[k], TWO[k]]) for k in pc.PRESENT})
res = []
for lab, B in (('14 batches (frozen)', B0), ('20 batches (updated)', B1)):
    o = fw.simulate(B, R, noise=True, seed=21)
    n = min(len(o[k]) for k in ['Dz_reactor', 'PDI', 'X_end', 'visc_final'])
    ok_all = fw.meets(o, n=n); ok_dp = fw.meets(o, keys=('Dz_reactor', 'PDI'), n=n)
    for j, rec in enumerate(['present 1.00/1.00/1.00 x ref', 'proposed 1.33/0.70/0.57 x ref', 'two-lever 1.33/1.00/0.57 x ref']):
        ok = ok_all[:, j]
        res.append(dict(model=lab, recipe=rec, PDI_med=np.median(o['PDI'][:, j]), PDI_p05=np.percentile(o['PDI'][:, j], 5), PDI_p95=np.percentile(o['PDI'][:, j], 95),
                        Dz_med=np.median(o['Dz_reactor'][:, j]), X_med=np.median(o['X_end'][:, j]), P_all4=ok.mean(),
                        P_Dz_PDI=ok_dp[:, j].mean()))
G = pd.DataFrame(res)
for c in ('PDI_med', 'PDI_p05', 'PDI_p95', 'Dz_med'): G[c] = G[c] / pc.spec_unit(c)      # x PDI_spec, x D_spec
G.to_csv(OUT + 'seq_update_guide.csv', index=False); print(G.round(3).to_string(index=False))
