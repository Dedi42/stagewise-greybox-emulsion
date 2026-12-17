"""Prior sensitivity: refit the physics blocks with (a) baseline priors, (b) all prior SDs x2, (c) no sign constraints, (d) both.
Reports posterior median and 90% interval, prior-to-posterior contraction (1 - sd_post/sd_prior) and, for PDI, the nested LOBO MAE."""
import sys, zlib, numpy as np, pandas as pd, pickle
import stage_twin as st, private_constants as pc
NIT = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
D, _ = st.load(); P = pickle.load(open(st.HERE + '/out/posteriors.pkl', 'rb'))
# prior of each reported parameter: (mean, sd, lower, upper) on the sampled scale; sd is multiplied by the scenario factor
# (b_df, l_df: per plant unit of fed DF, i.e. N(0.35, 0.35) and N(1.4, 1.4) per DF_aq,ref divided by DF_aq,ref)
DFR = pc.ref('DFaq_phm')
PRI = {('Dz_reactor', 'a_SE'): (0.4, 0.1, None, None), ('Dz_reactor', 'ln_ds'): (np.log(pc.seed_d_prior_nm()), 0.3, None, None),
       ('PDI', 'b_rho'): (-1.2, 0.4, None, 0), ('PDI', 'b_t'): (1.0, 0.5, 0, None), ('PDI', 'b_mix'): (0.5, 0.5, 0, None),
       ('PDI', 'b_aq'): (0.5, 0.5, 0, None), ('PDI', 'b_df'): (0.35 / DFR, 0.35 / DFR, 0, None), ('PDI', 'b_seed'): (-0.1, 0.2, None, 0),
       ('PDI', 'p_pilot'): (0.0, 1.0, None, None),
       ('lump', 'l_rho'): (2, 2, 0, None), ('lump', 'l_df'): (1.4 / DFR, 1.4 / DFR, 0, None),
       ('X_end', 'b_I'): (0.5, 0.25, 0, None), ('visc', 'delta'): (5, 3, 0, 20), ('visc', 'phi_m'): (0.64, 0.08, 0.5, 0.9),
       ('Tg', 'c'): (0, 15, None, None)}
rng = np.random.default_rng(0)
def prior_sd(m, s, lo, hi, sign):
    x = rng.normal(m, s, 400000)
    if sign or (lo is not None and hi is not None and (lo, hi) != (0, None)):
        if lo is not None and (sign or (lo, hi) in [(0, 20), (0.5, 0.9)]): x = x[x >= lo]
        if hi is not None and (sign or (lo, hi) in [(0, 20), (0.5, 0.9)]): x = x[x <= hi]
    return x.std()
mk = {'Dz_reactor': lambda d: st.DzBlock(), 'PDI': lambda d: st.PDIBlock(d, True), 'visc': None, 'Tg': lambda d: st.TgBlock(),
      'lump': lambda d: st.LumpBlock()}
V = pd.read_csv(st.HERE + '/out/visc_set.csv')
rows, lob = [], []
for lab, sc, sign in [('baseline', 1.0, True), ('prior SD x2', 2.0, True), ('no sign constraints', 1.0, False), ('SD x2, no signs', 2.0, False)]:
    st.SD_SCALE, st.SIGN = sc, sign
    fits = {}
    for b in ['Dz_reactor', 'PDI', 'Tg']:
        fits[b] = mk[b](D).fit(D, n=NIT, seed=11)
    Dp = D[D.pilot == 1].reset_index(drop=True); fits['lump'] = st.LumpBlock().fit(Dp, n=NIT, seed=11)
    fits['visc'] = st.ViscBlock().fit(V, n=NIT, seed=11)
    fits['X_end'] = st.XBlock(lump=fits['lump']).fit(D, n=NIT, seed=11)
    for (b, p), (m, s, lo, hi) in PRI.items():
        blk = fits[b]; v = blk.chain[:, blk.names.index(p)]
        sp = prior_sd(m, s * sc, lo, hi, sign)
        rows.append(dict(scenario=lab, block=b, param=p, p05=np.percentile(v, 5), median=np.median(v), p95=np.percentile(v, 95),
                         sd_post=v.std(), sd_prior=sp, contraction=1 - v.std() / sp, P_gt0=np.mean(v > 0)))
    # nested LOBO for PDI
    e = []
    for bb in D.batch:
        tr = D[D.batch != bb].reset_index(drop=True); te = D[D.batch == bb].reset_index(drop=True)
        k = st.PDIBlock(tr, True).fit(tr, n=NIT, seed=zlib.crc32(str(bb).encode()) % 1000)
        e.append(abs(np.exp(np.median(k.predict(te)[:, 0])) - te.PDI_end.values[0]) / pc.spec('PDI'))     # x PDI_spec
    lob.append(dict(scenario=lab, PDI_LOBO_MAE_x_PDI_spec=np.mean(e)))
    print(lab, 'PDI LOBO MAE', round(np.mean(e), 4), flush=True)
st.SD_SCALE, st.SIGN = 1.0, True
R = pc.params_public(pd.DataFrame(rows), loc_cols=('p05', 'median', 'p95'), spread_cols=('sd_post', 'sd_prior'))   # normalized, as Table S3
R.to_csv(st.HERE + '/out/prior_sensitivity.csv', index=False)
pd.DataFrame(lob).to_csv(st.HERE + '/out/prior_sensitivity_lobo.csv', index=False)
pd.set_option('display.width', 200); print(R.round(3).to_string(index=False))
