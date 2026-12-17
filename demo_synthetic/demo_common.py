"""Shared settings of the synthetic demo. Everything here is ILLUSTRATIVE and contains no plant value.

All recipe references are 1 (levers are already ratios to the reference recipe, x ref), the plant ranges of KCl and external
seed are 1 (levers are fractions of the range), and seed temperatures are differences dT (K) from a nominal reference. The few
constants that the physics needs in absolute form are generic illustrative choices, not the plant's:
  * size unit: D_spec = 100 (so that the literature prior of the external-seed diameter, median 40 nm, has a scale);
  * PDI_spec = 1 (PDI is modelled as PDI/PDI_spec); conversion X in %, X_spec = 93 % (illustrative);
  * an illustrative reference temperature T_ref (only k_d ratios, k_d(T_ref + dT)/k_d(T_ref), enter);
  * an illustrative timing: feed start at 0.09 and feed time 0.125 x feed_rel of an illustrative batch time, which leaves the
    rest of the batch time for the cook-out (the code states these in the time units of the private constants file);
  * blend-time geometry: the same illustrative impeller power number Po = 5 at both scales, T/D = 2 at both scales;
  * DF shots: one range unit = 0.25 x DF_aq,ref.
"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'stage_twin'))
import private_constants as pc

DEMO = {
    'recipe_ref': {'SP0_phm': 1.0, 'SPaq_phm': 1.0, 'SPtot_phm': 2.0, 'DFaq_phm': 1.0, 'DFfed_centre_phm': 1.0, 'S0_phm': 1.0,
                   't_shot_min': 1.0, 'feed_h': 1.0, 'rpm_seed': 1.0},
    'plant_range_max': {'KCl_phm': 1.0, 'seed_ext_phm': 1.0, 'DF_shot_phm': 0.25},
    'T_seed_ref_C': 70.0,                                 # illustrative, not plant values
    'timing': {'seed_stage_min': 45.0, 't_end_min': 480.0},   # illustrative, not plant values (feed start 0.09, feed 0.125 of the batch time)
    'spec': {'Dz_nm': 100.0, 'PDI': 1.0, 'eta_mPas': 1.0, 'X_pct': 93.0, 'solids_pct': [0.0, 100.0], 'pH': [0.0, 14.0],
             'coagulum_pct': 1.0, 'eta_eval_solids_pct': 50.0},
    'size_model': {'Dz_ref_nm': 100.0, 'Dz_strip_centre_nm': 100.0, 'SC_ref_pct': 1.0, 'seed_d_prior_median_nm': 40.0},
    'geometry': {'pilot': {'impeller_D_m': 1.0, 'vessel_T_m': 2.0, 'Po': 5.0},    # illustrative, not plant values
                 'prod': {'impeller_D_m': 1.0, 'vessel_T_m': 2.0, 'Po': 5.0}},
    't_shot_bounds': [0.05, 0.1],                         # bound / floor of latent shot times, in x ref
    'scale_aliases': {}, 'column_aliases': {}, 'earlier_models_xlsx': None,
}
pc.use_constants(DEMO)
import stage_twin as st        # noqa: E402  (after the demo constants are set)

LEVERS = ['SP0_rel', 'SPaq_rel', 'DFaq_rel', 'DF_shot_frac', 't_shot_rel', 'N_seed_rel', 'dT_seed_mean20_K', 'seed_ext_frac',
          'KCl_frac', 'feed_rel']
CSV = os.path.join(HERE, 'synthetic_batches.csv')
OUT = os.path.join(HERE, 'out')


def model_frame(S):
    """normalized synthetic table -> frame with the columns used by the blocks of stage_twin.py (demo units)"""
    D = pd.DataFrame({'batch': S.batch, 'scale': S.scale})
    for k in LEVERS:
        col, v = pc.to_plant(k, S[k].values.astype(float)); D[col] = v
    D['pilot'] = (D.scale == 'pilot').astype(int)
    D['kd_seed'] = [st.kd_ratio(t) for t in D.dT_seed_mean20]
    D['rho_s'] = D.SP0 * D.kd_seed
    D['S0'] = S.S0_rel.values * pc.ref('S0_phm')
    D['theta'] = [st.theta_mix(s, r) for s, r in zip(D.scale, D.rpm_seed)]
    D['t_cook'] = st.t_cook(D.feed_h)
    D['SC_mb100'] = pc.size('SC_ref_pct')               # mass-balance solids at the centring value (no recipe constants needed)
    if 'Dz_rel_spec' in S:
        D['Dz_end'] = S.Dz_rel_spec.values * pc.spec('Dz_nm')
        D['PDI_end'] = S.PDI_rel_spec.values * pc.spec('PDI')
        D['X_end'] = S.X_end_pct.values
        D['lump_pct'] = S.lump_rel_spec.values * pc.spec('coagulum_pct')
    return D
