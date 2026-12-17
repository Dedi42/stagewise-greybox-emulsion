"""Analysis 4 - calibration of the frozen forecast on the external batches B13-B18.
The frozen posterior-predictive samples are regenerated in memory with exactly the construction and seed of external_new_batches.py
(B12 protocol rows, DCS seed-shot time / seed temperature / agitation, forward.simulate(noise=True, seed=5)); the stored 5/50/95 %
limits of out/external_B13_B18.csv are checked to be reproduced before anything is computed. Lot codes are used only internally to
align the DCS feature file and are not written.
PIT u = P(Y_pred < y) + V * P(Y_pred = y), V ~ U(0,1) (randomised for ties; X_end is capped at 100 %), rng seed 4.
Band width: mean 90 % predictive width (p95 - p05) over B13-B18 vs the empirical SD of the seven B12-protocol batches B12-B18
(a normal distribution with that SD has a 90 % width of 3.29 SD).
D_z and PDI values, band widths and SDs are written in specification units (x D_spec, x PDI_spec).
Outputs: out/v13_extra/a4_pit.csv, a4_band_width.csv, fig_a4_pit.png/.tif"""
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import kstest
from common import *
from figstyle import style, NAVY, GREY, save

D, _ = load_cal(); B = fw.load_blocks(D=D)
F = pd.read_csv(OUT0 + 'dcs_seed_features_new.csv'); F['lot'] = F.lot.replace({'B15_dcs': 'B15'})
F = pd.concat([pd.DataFrame([dict(lot='B13', shot_duration_min=np.nan, T_mean20=np.nan, rpm_SM=pc.ref('rpm_seed'))]), F], ignore_index=True)
ref = D[D.batch == 'B12'].copy(); R = pd.concat([ref] * len(F), ignore_index=True)
R['batch'] = F.lot.values; R['t_shot'] = F.shot_duration_min.values; R['rpm_seed'] = F.rpm_SM.values
pc.set_levers(R, dT_seed_mean20_K=(F.T_mean20 - pc.T_ref_C()).fillna(0.0).values)   # DCS seed temperature (private) -> dT
o = fw.simulate(B, R, noise=True, seed=5)
E = pd.read_csv(OUT0 + 'external_B13_B18.csv')
assert list(E.lot) == list(F.lot), 'row alignment'
names = list(E.B)                                                     # B13..B18 (lot codes dropped from here on)
KEY = {'Dz': 'Dz_reactor', 'PDI': 'PDI', 'X': 'X_end'}
for k, ok in KEY.items():
    q = np.percentile(o[ok], [5, 50, 95], axis=0)
    assert np.allclose(q[0], E[f'{k}_p05']) and np.allclose(q[1], E[f'{k}_med']) and np.allclose(q[2], E[f'{k}_p95']), f'{k} not reproduced'
print('frozen external forecast reproduced exactly (p05/med/p95 of external_B13_B18.csv)')
rng = np.random.default_rng(4); rows = []
for k, ok in KEY.items():
    S = o[ok]
    for j, b in enumerate(names):
        y = E[k].values[j]; lt = np.mean(S[:, j] < y); eq = np.mean(S[:, j] == y)
        rows.append(dict(batch=b, prop=k, y=y, p05=np.percentile(S[:, j], 5), med=np.median(S[:, j]), p95=np.percentile(S[:, j], 95),
                         PIT=lt + rng.random() * eq, frac_tied=eq, draws=S.shape[0]))
PIT = to_spec_units(pd.DataFrame(rows), cols=('y', 'p05', 'med', 'p95'))     # D_z, PDI in x spec; PIT unchanged
PIT.to_csv(OUTX + 'a4_pit.csv', index=False)
# band width vs empirical spread of B12-B18
b12 = D[D.batch == 'B12'].iloc[0]
emp = {'Dz': np.r_[b12.Dz_end, E.Dz.values], 'PDI': np.r_[b12.PDI_end, E.PDI.values], 'X': np.r_[b12.X_end, E.X.values]}
emp = {k: v / pc.spec_unit(k) for k, v in emp.items()}                 # widths and SDs in x spec (X in %)
bw = []
for k in KEY:
    g = PIT[PIT.prop == k]; w = (g.p95 - g.p05).mean(); sd = emp[k].std(ddof=1)
    r = dict(prop=k, mean_band_width_90=w, empirical_SD_B12_B18=sd, n_emp=len(emp[k]), normal_90_width_of_emp_SD=3.29 * sd, width_ratio=w / (3.29 * sd),
             mean_PIT=g.PIT.mean(), n_PIT_lt_0p1=int((g.PIT < 0.1).sum()), n_PIT_gt_0p9=int((g.PIT > 0.9).sum()), n_PIT_lt_0p05=int((g.PIT < 0.05).sum()),
             n_PIT_gt_0p95=int((g.PIT > 0.95).sum()), KS_uniform_p=kstest(g.PIT, 'uniform').pvalue, covered_90=int(((g.y >= g.p05) & (g.y <= g.p95)).sum()))
    if k in ('Dz', 'PDI'):
        lw = (np.log(g.p95) - np.log(g.p05)).mean(); lsd = np.log(emp[k]).std(ddof=1)
        r.update(mean_band_width_90_ln=lw, empirical_SD_ln=lsd, width_ratio_ln=lw / (3.29 * lsd))
    bw.append(r)
BW = pd.DataFrame(bw); BW.to_csv(OUTX + 'a4_band_width.csv', index=False)
pd.set_option('display.width', 250); print(PIT.round(3).to_string(index=False)); print(BW.round(3).T.to_string())
# figure: PIT values per property (rank-histogram style, 5 bins) - expected count per bin = 6/5
style()
fig, ax = plt.subplots(1, 3, figsize=(7, 2.2), sharey=True)
for a, (k, lab) in zip(ax, [('Dz', r'$D_z$'), ('PDI', 'PDI'), ('X', r'$X$')]):
    u = PIT[PIT.prop == k].PIT.values
    a.hist(u, bins=np.linspace(0, 1, 6), color=NAVY, edgecolor='white', lw=0.6)
    a.axhline(len(u) / 5, color=GREY, ls='--', lw=0.8)
    a.plot(u, np.full_like(u, 0.12), '|', color='black', ms=7, mew=0.9)
    a.set_xlim(0, 1); a.set_xticks([0, .2, .4, .6, .8, 1]); a.set_xlabel('PIT')
    a.set_title(lab, fontsize=9, pad=3)
ax[0].set_ylabel('Count (6 batches)'); ax[0].set_ylim(0, 4.2); ax[0].set_yticks([0, 1, 2, 3, 4])
for a, L in zip(ax, 'abc'): a.text(-0.02, 1.03, f'({L})', transform=a.transAxes, fontsize=9, fontweight='bold', ha='right', va='bottom')
fig.tight_layout(pad=0.3, w_pad=0.6); save(fig, OUTX + 'fig_a4_pit')
