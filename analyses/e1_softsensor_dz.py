"""E1 (additional analysis): mid-batch soft sensor for the end-of-batch D_z.
If the particle number is conserved after time t, D_z(end) = D_z(t) * (wp_end/wp_t)^(1/3), with wp the polymer mass fraction
of the latex (recipe constant per unit conversion x conversion). A single offset c (late particle loss) is estimated
leave-one-batch-out. Production batches B6-B18 (verified in-process file, private). Compared with the same-scale mean and with
the recipe-only stage-wise grey-box model (LOBO for B6-B12, frozen blind predictions for B13-B18). Times are fractions of the
batch time. Output: analyses/out/e1_softsensor_dz.csv (relative errors only)."""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from common_analyses import OUT, RES, inprocess_pivot, wp_per_conv

V, P = inprocess_pivot()
K = {tf: wp_per_conv(tf) for tf in (0.1, 0.2, 0.4, 0.6, 1.0)}       # wp/(X/100) at the fraction tf of the batch time (private)
B = [b for b in P.index]; n = len(B)
lnD600 = np.log(P[('Dz', 1.0)].values); X600 = P[('conv', 1.0)].values
# recipe-only stage-wise model
L = pd.read_csv(OUT / 'lobo_Dz_reactor.csv').set_index('batch')
E = pd.read_csv(OUT / 'external_B13_B18.csv').set_index('B')
rec = np.array([np.exp(L.med[b]) if b in L.index else E.Dz_med[b] for b in B])
meas = np.exp(lnD600)
out = []
def metr(name, pred):
    e = pred / meas - 1
    out.append(dict(predictor=name, MAPE_pct=100 * np.mean(abs(e)), bias_pct=100 * np.mean(e),
                    spearman=spearmanr(meas, pred)[0], n=n))
# same-scale mean, LOBO
mean_pred = np.array([np.exp(np.mean(np.delete(lnD600, i))) for i in range(n)]); metr('same-scale mean (LOBO)', mean_pred)
metr('recipe-only stage-wise model (LOBO B6-B12, frozen B13-B18)', rec)
for t in (0.4, 0.6):
    raw = np.log(P[('Dz', t)].values) + np.log(K[1.0] * X600 / (K[t] * P[('conv', t)].values)) / 3
    pred = []
    for i in range(n):
        c = np.mean(np.delete(lnD600 - raw, i))
        x6 = np.mean(np.delete(X600, i))                        # final conversion unknown at time t: use LOBO mean
        r_i = np.log(P[('Dz', t)].values[i]) + np.log(K[1.0] * x6 / (K[t] * P[('conv', t)].values[i])) / 3
        pred.append(np.exp(r_i + c))
    metr(f'soft sensor from {t:.1f} of batch time (N conserved + LOBO offset)', np.array(pred))
    metr(f'conserved-N, no offset, from {t:.1f}', np.exp(raw))
R = pd.DataFrame(out); print(R.round(3).to_string()); R.to_csv(RES / 'e1_softsensor_dz.csv', index=False)
