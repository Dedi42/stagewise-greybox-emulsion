"""E11 (additional analysis): proper scoring of the 90% intervals of the calibrated model vs the priors-only model in the LOBO
folds (n_train = 13) of the learning-curve run (stage_twin/out/v13_extra/a1_learning_curve_pred.csv, written by
stage_twin/v13_extra/a1_learning_curve.py with D_z and PDI already in specification units).
Interval score IS = (hi - lo) + (2/0.1)(lo - y)+ + (2/0.1)(y - hi)+ (Gneiting and Raftery, 2007), in the units of each property
(D_z relative to the measured value, %, PDI in x PDI_spec, X in % points); paired bootstrap over batches.
Output: analyses/out/e11_interval_score.csv"""
import numpy as np, pandas as pd
from common_analyses import OUT, RES
CAL, PRIOR = 'grey-box model (calibrated)', 'prior-only grey-box model'      # model labels of a1_learning_curve.py
P = pd.read_csv(OUT / 'v13_extra' / 'a1_learning_curve_pred.csv'); P = P[P.n_train == 13]
rng = np.random.default_rng(11); rows = []
for k in ['Dz', 'PDI', 'X']:
    Q = P[P.prop == k]; g = {m: Q[Q.model == m].set_index('batch') for m in [CAL, PRIOR]}
    b = g[CAL].index.intersection(g[PRIOR].index)
    def sc(m):
        d = g[m].loc[b]; y, lo, hi = d.y.values, d.lo.values, d.hi.values
        f = (100 / y) if k == 'Dz' else 1.0              # PDI is already in x PDI_spec in the a1 output
        IS = ((hi - lo) + 20 * np.clip(lo - y, 0, None) + 20 * np.clip(y - hi, 0, None)) * f
        return IS, (hi - lo) * f, ((y >= lo) & (y <= hi)), abs(d.pred.values - y) * f
    c, p = sc(CAL), sc(PRIOR)
    dif = [np.mean(c[0][i] - p[0][i]) for i in [rng.integers(0, len(b), len(b)) for _ in range(4000)]]
    rows.append(dict(property=k, n=len(b), IS_calibrated=c[0].mean(), IS_priors_only=p[0].mean(), width_calibrated=c[1].mean(), width_priors_only=p[1].mean(),
                     cover_calibrated=c[2].mean(), cover_priors_only=p[2].mean(), AE_calibrated=c[3].mean(), AE_priors_only=p[3].mean(),
                     dIS=c[0].mean() - p[0].mean(), dIS_lo95=np.percentile(dif, 2.5), dIS_hi95=np.percentile(dif, 97.5)))
R = pd.DataFrame(rows); print(R.round(3).to_string()); R.to_csv(RES / 'e11_interval_score.csv', index=False)
