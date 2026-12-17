"""Recipe guide: probability that a recipe meets the product specification (joint over the items the model predicts),
on a grid of plant levers inside the ranges already run at production / pilot scale (no extrapolation).
Grid in normalized levels (x ref; seed temperature as dT in K from T_ref), converted to plant units with private_constants.py;
the output grid is written in the normalized levels."""
import numpy as np, pandas as pd, itertools
import stage_twin as st, forward as fw, private_constants as pc
OUT = st.HERE + '/out/'
LEV = ['SP0_rel', 'SPaq_rel', 't_shot_rel', 'N_seed_rel', 'dT_seed_mean20_K']
GRID = [(2 / 3, 1.0, 4 / 3), (0.4, 0.7, 1.0, 1.3), (4 / 7, 6 / 7, 1.0, 8 / 7), (5 / 7, 1.0), (-4.0, 0.0)]


def grid_rows(D):
    """the 192-recipe grid on the B12 protocol (other levers at the reference)"""
    ref = D[D.batch == 'B12'].copy(); ref['batch'] = 'REF'; pc.set_levers(ref, t_shot_rel=1.0)
    grid = np.array(list(itertools.product(*GRID)), float)
    R = pd.concat([ref] * len(grid), ignore_index=True)
    pc.set_levers(R, **{k: grid[:, j] for j, k in enumerate(LEV)})
    return R, pd.DataFrame(grid, columns=LEV)


if __name__ == '__main__':
    D, _ = st.load(); B = fw.load_blocks(D=D)
    R, G = grid_rows(D)
    o = fw.simulate(B, R, noise=True, seed=21)
    S = fw.SPEC(); dz, pdi, x, vi = S['Dz_reactor'][1], S['PDI'][1], S['X_end'][0], S['visc_final'][1]
    n = min(len(o[k]) for k in ['Dz_reactor', 'PDI', 'X_end', 'visc_final'])
    ok = fw.meets(o, n=n)
    res = G.copy()
    for k in ['Dz_reactor', 'Dz_final', 'PDI', 'X_end', 'visc_final']:
        res[k + '_med'] = np.median(o[k], axis=0)
    res['P_Dz'] = (o['Dz_reactor'] <= dz).mean(0); res['P_PDI'] = (o['PDI'] <= pdi).mean(0)
    res['P_X'] = (o['X_end'] >= x).mean(0); res['P_visc'] = (o['visc_final'] <= vi).mean(0)
    res['P_joint'] = ok.mean(0); res['P_Dz_final'] = (o['Dz_final'] <= dz).mean(0)
    k = min(n, len(o['Dz_final'])); okp = fw.meets(o, keys=('Dz_final', 'PDI', 'X_end', 'visc_final'), n=k)
    res['P_joint_product'] = okp.mean(0); res['P_three_no_visc'] = fw.meets(o, keys=('Dz_reactor', 'PDI', 'X_end'), n=n).mean(0)
    res['MC_SE_joint'] = np.sqrt(res.P_joint * (1 - res.P_joint) / n)
    res = pc.spec_columns(res)                          # medians in x D_spec, x PDI_spec, x eta_spec
    res = res.sort_values('P_joint', ascending=False); res.to_csv(OUT + 'design_grid_prod.csv', index=False)
    pd.set_option('display.width', 250)
    print(res.head(12).round(3).to_string(index=False))
    base = res[np.isclose(res.SP0_rel, 1) & np.isclose(res.SPaq_rel, 1) & np.isclose(res.t_shot_rel, 1) & np.isclose(res.N_seed_rel, 1)
               & np.isclose(res.dT_seed_mean20_K, 0)]
    print('reference recipe (all levers 1 x ref, dT = 0):'); print(base.round(3).to_string(index=False))
