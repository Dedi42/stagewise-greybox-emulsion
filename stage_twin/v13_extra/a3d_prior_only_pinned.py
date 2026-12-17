"""Analysis 3(d), usable version: prior-only model with the D_z intercept pinned at ln D_ref (d0 has no prior in stage_twin.py, so the
raw prior-only D_z - and hence P(all four), whose viscosity item also depends on D_z - is undefined; see a0_prior_only_dz.py).
Prior-only chains of a3 (PDI, lump, X, visc, strip; seed 77-82) + pinned D_z chain (a0). Same items, grid and seed (21) as a3.
Also ranks the grid by P(PDI and X inside the specification), which does not involve D_z at all.
Outputs: out/v13_extra/a3d_prior_only_pinned_items.csv, a3d_prior_only_pinned_grid.csv"""
import pickle
from a3_forecast_robustness import *

if __name__ == '__main__':
    ch = pickle.load(open(OUTX + 'a3_refit_chains.pkl', 'rb'))['prior-only']
    ch = dict(ch); ch['Dz'] = pickle.load(open(OUTX + 'a0_prior_only_dz_pinned_chain.pkl', 'rb'))
    B = assemble(ch)
    T = pd.DataFrame(item_table(B, 'prior-only model, d0 pinned ln D_ref')); T.to_csv(OUTX + 'a3d_prior_only_pinned_items.csv', index=False)
    G = grid_rows(); a, b, c, v, j = items(fw.simulate(B, G, noise=True, seed=21))
    res = G[LEV].copy(); res['P_all4'] = j.mean(0); res['P_PDI_X'] = (b & c).mean(0); res['P_PDI'] = b.mean(0); res['P_X'] = c.mean(0)
    res['rank_all4'] = res.P_all4.rank(ascending=False, method='min').astype(int); res['rank_PDI_X'] = res.P_PDI_X.rank(ascending=False, method='min').astype(int)
    res = res.sort_values('P_all4', ascending=False); res.to_csv(OUTX + 'a3d_prior_only_pinned_grid.csv', index=False)
    pd.set_option('display.width', 250)
    print(T.round(3).to_string(index=False)); print(res.head(6).round(3).to_string(index=False))
    print(res.sort_values('P_PDI_X', ascending=False).head(4).round(3).to_string(index=False))
    print(pd.concat([res[is_recipe(res, pc.PRESENT)], res[is_recipe(res, pc.PROPOSED)]]).round(3).to_string(index=False))
