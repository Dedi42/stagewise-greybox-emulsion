"""E5 (additional analysis): paired bootstrap over batches (4000 resamples, seed 1) of the LOBO error difference
(average of stage-wise + ridge) minus (stage-wise alone) and minus (best other predictor of Table 3), per property
(bench_ml.py predictions, D_z and PDI in specification units). Also the D_z noise ceiling: Spearman a perfect model could
reach on 7 production batches given the measured replicate scatter (ln units).
Output: analyses/out/e5_bootstrap.csv, e5_noise_ceiling.json"""
import numpy as np, pandas as pd, json
from scipy.stats import spearmanr
from common_analyses import OUT, RES, st, inprocess_pivot
MODEL = 'stage-wise grey-box model'                     # model label of bench_ml.py
P = pd.read_csv(OUT / 'bench_ml_pred.csv'); B = pd.read_csv(OUT / 'bench_ml.csv')
def met(y, p, k): return 100 * np.mean(abs(p - y) / y) if k == 'Dz' else np.mean(abs(p - y))
f = {'Dz': (np.log, np.exp), 'PDI': (np.log, np.exp), 'X': (lambda z: z, lambda z: z)}
rng = np.random.default_rng(1); rows = []
for k in ['Dz', 'PDI', 'X']:
    g = lambda m: P[(P.property == k) & (P.model == m)].set_index('batch')
    tw = g(MODEL); b = tw.index.values; y = tw.y.values
    best = B[(B.property == k) & ~B.model.isin([MODEL, 'same-scale mean (classical)'])].sort_values('error').iloc[0].model
    ens = f[k][1](0.5 * f[k][0](tw.pred.values) + 0.5 * f[k][0](g('ridge regression (classical)').loc[b].pred.values))
    for ref_name, ref in [('stage-wise alone', tw.pred.values), (f'best other ({best})', g(best).loc[b].pred.values)]:
        d = [met(y[i], ens[i], k) - met(y[i], ref[i], k) for i in [rng.integers(0, len(b), len(b)) for _ in range(4000)]]
        rows.append(dict(property=k, comparison=f'average minus {ref_name}', diff=met(y, ens, k) - met(y, ref, k),
                         lo95=np.percentile(d, 2.5), hi95=np.percentile(d, 97.5), P_average_better=np.mean(np.array(d) < 0)))
R = pd.DataFrame(rows); pd.set_option('display.width', 220); print(R.round(4).to_string()); R.to_csv(RES / 'e5_bootstrap.csv', index=False)
# noise ceiling for D_z (production): replicate scatter from the B12-protocol batches B12-B18 (same recipe), total from B6-B12
V, _ = inprocess_pivot(); V = V[V.tf == 1.0]
s_rep = np.log(V[V.batch.isin(['B12', 'B13', 'B14', 'B15', 'B16', 'B17', 'B18'])].Dz).std(ddof=1)
D, _ = st.load(); s_tot = np.log(D[D.pilot == 0].Dz_end).std(ddof=1); s_sig = np.sqrt(max(s_tot**2 - s_rep**2, 0))
r = []
for _ in range(20000):
    t = rng.normal(0, s_sig, 7); r.append(spearmanr(t, t + rng.normal(0, s_rep, 7))[0])
r = np.array(r)
out = dict(sd_ln_replicate_B12_B18=s_rep, sd_ln_total_B6_B12=s_tot, sd_ln_signal=s_sig, share_of_variance_noise=s_rep**2 / s_tot**2,
           perfect_model_spearman_median=float(np.median(r)), perfect_model_spearman_p05=float(np.percentile(r, 5)),
           P_perfect_model_spearman_le_observed_minus0857=float(np.mean(r <= -0.857)))
print(json.dumps(out, indent=1)); json.dump(out, open(RES / 'e5_noise_ceiling.json', 'w'), indent=1)
