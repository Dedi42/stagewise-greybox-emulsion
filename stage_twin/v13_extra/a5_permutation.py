"""Analysis 5 - permutation test of the PDI leave-one-batch-out error ratio.
The recipe/process inputs (all columns of data/X_recipes.csv except batch and scale, plus the derived states kd_seed, rho_s, S0, theta,
t_cook, SC_mb100) are permuted across batches WITHIN each scale (7 pilot, 7 plant), so the pilot/plant label stays with its measured
PDI and the same-scale-mean baseline is unchanged; only the recipe -> PDI link is broken. For each of 50 permutations (rng seed 5) the
PDI block of stage_twin.py is refitted in a full nested LOBO (14 folds, NIT iterations, fold seed = crc32(batch) % 1000 as run_fit.py)
and the ratio MAE(grey-box model) / MAE(same-scale mean) is computed (MAE in x PDI_spec). The unpermuted data are run with the same settings.
Assumption: under H0 (recipes carry no information on PDI beyond scale) batches are exchangeable within scale.
Outputs: out/v13_extra/a5_permutation.csv, a5_permutation_summary.csv"""
import sys, zlib
from multiprocessing import Pool
from common import *

NIT = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
NPERM = 50
D, _ = load_cal()
RECIPE = [c for c in pd.read_csv(ROOT + '/data/X_recipes.csv').columns if c not in ('batch', 'scale')] + \
         ['kd_seed', 'rho_s', 'S0', 'theta', 't_cook', 'SC_mb100']
PDIS = pc.spec('PDI')                     # errors in specification units (x PDI_spec)
y = D.PDI_end.values / PDIS


def mean_lobo():
    return np.array([D[(D.batch != b) & (D.scale == s)].PDI_end.mean() for b, s in zip(D.batch, D.scale)]) / PDIS


def lobo(Dp):
    med = []
    for b in Dp.batch:
        tr = Dp[Dp.batch != b].reset_index(drop=True); te = Dp[Dp.batch == b].reset_index(drop=True)
        k = st.PDIBlock(tr, True).fit(tr, n=NIT, seed=zlib.crc32(str(b).encode()) % 1000)
        med.append(np.exp(np.median(k.predict(te)[:, 0])) / PDIS)
    return np.array(med)


def run(p):
    Dp = D.copy()
    if p > 0:
        rng = np.random.default_rng([5, p])
        for s in Dp.scale.unique():
            idx = np.where(Dp.scale == s)[0]; perm = rng.permutation(idx)
            Dp.loc[idx, RECIPE] = D.loc[perm, RECIPE].values
    m = lobo(Dp)
    return p, m


if __name__ == '__main__':
    base = mean_lobo(); mae_base = np.mean(np.abs(base - y))
    with Pool(22) as pool: res = pool.map(run, range(NPERM + 1), chunksize=1)
    rows = []
    for p, m in res:
        mae = np.mean(np.abs(m - y))
        rows.append(dict(perm=p, permuted=p > 0, MAE_model=mae, MAE_mean=mae_base, ratio=mae / mae_base,
                         MAE_model_prod=np.mean(np.abs(m - y)[D.pilot.values == 0]), MAE_model_pilot=np.mean(np.abs(m - y)[D.pilot.values == 1])))
    R = pd.DataFrame(rows); R.to_csv(OUTX + 'a5_permutation.csv', index=False)
    true = R[~R.permuted].ratio.values[0]; perm = R[R.permuted].ratio.values
    S = dict(n_perm=len(perm), true_ratio=true, perm_median=np.median(perm), perm_p05=np.percentile(perm, 5), perm_p95=np.percentile(perm, 95),
             perm_min=perm.min(), perm_max=perm.max(), n_perm_le_true=int((perm <= true).sum()),
             p_value_one_sided=(1 + (perm <= true).sum()) / (1 + len(perm)), frac_perm_below_1=float((perm < 1).mean()), MAE_mean=mae_base,
             true_MAE_model=R[~R.permuted].MAE_model.values[0])
    pd.DataFrame([S]).to_csv(OUTX + 'a5_permutation_summary.csv', index=False)
    print(pd.Series(S).round(4).to_string())
