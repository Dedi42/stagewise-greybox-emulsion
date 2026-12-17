"""Additional analyses: like-for-like comparisons with bootstrap, probabilistic and cluster-aware direction scores,
viscosity gel-risk and station errors, lump pass/fail, E_a sensitivity of the seed-temperature lever."""
import numpy as np, pandas as pd, pickle, json
import stage_twin as st, forward as fw, private_constants as pc
OUT = st.HERE + '/out/'; rng = np.random.default_rng(1); res = {}
D, _ = st.load()
EM = pc.earlier_models_xlsx()          # optional private workbook of the earlier PBE models; None: those comparisons are skipped

# ---- 1. same-subset comparisons (paired bootstrap over batches): earlier PBE models (if configured) and same-scale mean
def boot(d, B=4000):
    d = np.asarray(d); i = rng.integers(0, len(d), (B, len(d))); m = d[i].mean(1); return np.percentile(m, [2.5, 97.5])
Ld = pd.read_csv(OUT + 'lobo_Dz_reactor.csv'); Lp = pd.read_csv(OUT + 'lobo_PDI.csv'); Lx = pd.read_csv(OUT + 'lobo_X_end.csv')
DZS, PDIS = pc.spec('Dz_nm'), pc.spec('PDI')        # D_z and PDI in specification units in all public tables
stage = pd.DataFrame({'batch': Ld.batch, 'Dz': np.exp(Ld.y) / DZS, 'Dz_st': np.exp(Ld.med) / DZS}).merge(
    pd.DataFrame({'batch': Lp.batch, 'PDI': np.exp(Lp.y) / PDIS, 'PDI_st': np.exp(Lp.med) / PDIS})).merge(
    pd.DataFrame({'batch': Lx.batch, 'X': Lx.y, 'X_st': Lx.med}))
rows = []
def add(name, sub, ycol, a, b, rel):
    ea = np.abs(sub[a] - sub[ycol]) / (sub[ycol] if rel else 1) * (100 if rel else 1)
    eb = np.abs(sub[b] - sub[ycol]) / (sub[ycol] if rel else 1) * (100 if rel else 1)
    ci = boot(ea.values - eb.values)
    rows.append(dict(comparison=name, n=len(sub), stage=ea.mean(), other=eb.mean(), diff=ea.mean() - eb.mean(), ci_lo=ci[0], ci_hi=ci[1]))
W = stage.copy()
if EM:
    v3 = pd.read_excel(EM['path'], EM['sheet_v3']); v3 = v3[v3.model.str.contains('Mie')]
    oj = pd.read_excel(EM['path'], EM['sheet_original']); jt = oj[oj.t == oj.t.max()]          # end-of-batch rows
    W = W.merge(v3[['batch', 'Dz_p', 'PDI_p']], on='batch', how='left').merge(
        jt[['B', 'Dz_tw', 'PDI_tw', 'X_tw']].rename(columns={'B': 'batch'}), on='batch', how='left')
    for c in ('Dz_p', 'Dz_tw'): W[c] = W[c] / DZS
    for c in ('PDI_p', 'PDI_tw'): W[c] = W[c] / PDIS
    s3 = W[W.Dz_p.notna()]; so = W[W.Dz_tw.notna()]
    add('Dz MAPE (%): stage vs refitted PBE v3', s3, 'Dz', 'Dz_st', 'Dz_p', True)
    add('PDI MAE (x PDI_spec): stage vs refitted PBE v3', s3, 'PDI', 'PDI_st', 'PDI_p', False)
    add('Dz MAPE (%): stage vs original PBE (production)', so, 'Dz', 'Dz_st', 'Dz_tw', True)
    add('PDI MAE (x PDI_spec): stage vs original PBE (production)', so, 'PDI', 'PDI_st', 'PDI_tw', False)
    add('X MAE (pt): stage vs original PBE (production)', so, 'X', 'X_st', 'X_tw', False)
W['scale'] = np.where(W.batch.str.startswith('P'), 'P', 'B')
for col, nm, rel in [('Dz', 'Dz MAPE (%)', True), ('PDI', 'PDI MAE (x PDI_spec)', False), ('X', 'X MAE (pt)', False)]:
    W[col + '_mean'] = [W[(W.scale == r.scale) & (W.batch != r.batch)][col].mean() for _, r in W.iterrows()]
    add(f'{nm}: stage vs same-scale mean (all 14)', W, col, col + '_st', col + '_mean', rel)
    add(f'{nm}: stage vs same-scale mean (production, 7)', W[W.scale == 'B'], col, col + '_st', col + '_mean', rel)
C = pd.DataFrame(rows); C.to_csv(OUT + 'same_subset_comparison.csv', index=False); print(C.round(4).to_string(index=False))

# ---- 2. direction: probabilistic score and cluster-aware bootstrap
Dd = pd.read_csv(OUT + 'directional.csv'); Dd['up'] = (Dd.obs_change > 0).astype(float)
Dd['P_correct'] = np.where(Dd.up == 1, Dd.P_increase, 1 - Dd.P_increase)
a = Dd[Dd.above_noise.astype(bool)].copy()
a['anchor'] = a.pair.str.split(' vs ').str[1]
brier = ((a.P_increase - a.up) ** 2).mean()
conf = a[(a.P_correct >= 0.8) | (a.P_correct <= 0.2)]
anchors = a.anchor.unique(); bs = []
for _ in range(4000):
    pick = rng.choice(anchors, len(anchors)); sub = pd.concat([a[a.anchor == k] for k in pick])
    bs.append(sub.sign_ok.astype(bool).mean())
from scipy.stats import binomtest
k_ = int(a.sign_ok.astype(bool).sum()); bt_ = binomtest(k_, len(a), 0.5, alternative='greater'); ci_ = binomtest(k_, len(a)).proportion_ci(method='exact')
brier_mean = ((a.P_increase_mean - a.up) ** 2).mean() if 'P_increase_mean' in a else np.nan
dres = dict(n_above=len(a), correct=k_, sign_test_p=bt_.pvalue, share_exact_ci=[ci_.low, ci_.high], brier_mean_response=brier_mean,
            n_forced_certain_mean=int(((a.P_increase_mean == 0) | (a.P_increase_mean == 1)).sum()) if 'P_increase_mean' in a else None,
            brier=brier, brier_uninformed=0.25,
            n_confident=len(conf), confident_correct=int((conf.P_correct >= 0.8).sum()),
            cluster_boot_share_ci=list(np.percentile(bs, [2.5, 97.5])), anchors=list(anchors),
            P_correct_by_pair=dict(zip(a.pair + ' ' + a.property, a.P_correct.round(3))))
print(json.dumps(dres, indent=1)); json.dump(dres, open(OUT + 'direction_scores.json', 'w'), indent=1)

# ---- 3. viscosity: gel-risk share and station errors
B = fw.load_blocks(D=D); ref = D[D.batch == 'B12'].copy(); ref['batch'] = 'REF'; pc.set_levers(ref, t_shot_rel=1.0)
o = fw.simulate(B, ref, noise=True, seed=9)
v = B['visc'].chain; w = pc.spec('eta_eval_solids_pct') / 100; vs = pc.spec('eta_mPas'); phi = w / (w + (1 - w) / 0.997 * 0.98); k = min(len(v), len(o['Dz_final']))
ratio = phi * (1 + v[:k, 0:1] / (o['Dz_final'][:k] / 2)) ** 3 / v[:k, 1:2]
GEL = pc.C()['spec'].get('eta_gel_mPas') or 1e4   # gel indicator (private constants; generic default, not a spec limit)
Lv = pd.read_csv(OUT + 'lobo_visc.csv'); Vs = pd.read_csv(OUT + 'visc_set.csv'); Vs['idx'] = Vs.groupby('batch').cumcount()
Lv = Lv.merge(Vs[['batch', 'idx', 'station']], on=['batch', 'idx'], how='left')
Lv['ape'] = np.abs(np.exp(Lv.med) / np.exp(Lv.y) - 1) * 100
vres = dict(P_phi_ratio_gt_095=float((ratio > 0.95).mean()), P_visc_gt_gel=float((o['visc_final'] > GEL).mean()),
            corr_delta_phim=float(np.corrcoef(v[:, 0], v[:, 1])[0, 1]),
            median_ape_by_station=Lv.groupby('station').ape.median().round(1).to_dict(),
            P_visc_le_spec_given_ratio_lt095=float((o['visc_final'][:k][ratio < 0.95] <= vs).mean()))
print(vres); json.dump(vres, open(OUT + 'visc_checks.json', 'w'), indent=1)

# ---- 4. lumps: pass/fail and DF effect interval
Ll = pd.read_csv(OUT + 'lobo_lump.csv'); ce = pd.read_csv(OUT + 'cause_effect.csv')
r = ce[(ce.scale == 'pilot') & (ce.lever == 'DFaq_rel') & (ce.property == 'lump_pilot')].iloc[0]
cs = pc.spec('coagulum_pct')
lres = dict(pass_fail_stage=float(((np.exp(Ll.med) <= cs) == (np.exp(Ll.y) <= cs)).mean()),
            DF_effect_rel_median=float(r.rel_pct), DF_effect_x_coagulum_limit=[float(r.d_p05), float(r.d_median), float(r.d_p95)],
            y_low_x_coagulum_limit=float(r.y_low))   # cause_effect.csv is already in specification units
print(lres); json.dump(lres, open(OUT + 'lump_checks.json', 'w'), indent=1)

# ---- 5. E_a sensitivity of the seed-temperature lever (PDI and Dz at production scale; dT = -4 K vs 0)
ea = []
for E in [110e3, 125e3, 140e3, 155e3, 170e3]:
    R = pd.concat([ref, ref], ignore_index=True); pc.set_levers(R, dT_seed_mean20_K=np.array([-4.0, 0.0]))
    st.EA_KD = E; oo = fw.simulate(B, R, noise=False, seed=5)
    ea.append(dict(Ea_kJ=E / 1e3, dPDI_x_PDI_spec=float(np.median(oo['PDI'][:, 1] - oo['PDI'][:, 0]) / PDIS),
                   dDz_x_D_spec=float(np.median(oo['Dz_reactor'][:, 1] - oo['Dz_reactor'][:, 0]) / DZS)))
st.EA_KD = 140e3
E = pd.DataFrame(ea); E.to_csv(OUT + 'Ea_sensitivity.csv', index=False); print(E.round(4).to_string(index=False))
