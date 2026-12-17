"""Single loader for the confidential plant constants of the stage-wise grey-box model (code name stage_twin).

The public code states recipe levels in normalized form, as in the article and its Supplementary Material:
  * ratio to the reference recipe (x ref; reference = production protocol of B12) for SP0, SPaq, DFaq, seed-shot time,
    seed-stage agitation and feed time;
  * fraction of the plant range (0-1) for KCl, external seed and DF shots;
  * seed temperature as a difference dT (K) from the reference seed temperature T_ref;
  * D_z, PDI and viscosity limits as the product specification (D_spec, PDI_spec, eta_spec).
The calibrated constants of the frozen model (frozen_forecast/posteriors.pkl) are in plant units, so the normalized levels are
converted here with the constants of config/private_constants.json. That file holds the reference recipe, the plant ranges,
the specification limits, the vessel geometry and the size-model centring constants. It is NOT distributed (see .gitignore);
config/private_constants.TEMPLATE.json lists its keys. The values are confidential and are not shared. The fixed amounts of the mass balance are read from data/recipe_constants.json, which is also proprietary.

Every script that needs a constant calls the functions below; importing this module does not read the file, so all modules
import without it, and a run without it stops with PrivateConstantsMissing and a clear message.
"""
import json, math, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.environ.get('PRIVATE_CONSTANTS_JSON', os.path.join(ROOT, 'config', 'private_constants.json'))
RECIPE_CONSTANTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'recipe_constants.json')


class PrivateConstantsMissing(RuntimeError):
    pass


_C = None
_RC = None


def _fail(what, path):
    raise PrivateConstantsMissing(
        f'{what} not found or incomplete: {path}\n'
        'The reference recipe, plant ranges, specification limits and vessel geometry are confidential and are not part of the '
        'public deposit. Copy config/private_constants.TEMPLATE.json to config/private_constants.json and fill in the values '
        '(the values are not shared), or set PRIVATE_CONSTANTS_JSON to its path.')


def _nulls(d, pre=''):
    out = []
    if isinstance(d, dict):
        for k, v in d.items():
            if not k.startswith('_'): out += _nulls(v, f'{pre}{k}.')
    elif isinstance(d, list):
        for i, v in enumerate(d): out += _nulls(v, f'{pre}{i}.')
    elif d is None:
        out.append(pre.rstrip('.'))
    return out


def C():
    """the private constants (dict); raises PrivateConstantsMissing if the file is absent or still has null values"""
    global _C
    if _C is None:
        if not os.path.isfile(PATH): _fail('config/private_constants.json', PATH)
        with open(PATH, encoding='utf-8') as f: c = json.load(f)
        miss = [k for k in _nulls(c) if not k.startswith('earlier_models_xlsx')]
        if miss: _fail('values for ' + ', '.join(miss[:6]) + (' ...' if len(miss) > 6 else ''), PATH)
        _C = c
    return _C


def recipe_constants():
    """fixed recipe amounts of the mass balance (proprietary, data/recipe_constants.json, not distributed)"""
    global _RC
    if _RC is None:
        if not os.path.isfile(RECIPE_CONSTANTS): _fail('data/recipe_constants.json', RECIPE_CONSTANTS)
        with open(RECIPE_CONSTANTS, encoding='utf-8') as f: _RC = json.load(f)
    return _RC


# ------------------------------------------------------------------ accessors
def ref(name):
    """reference recipe level in plant units: SP0_phm, SPaq_phm, SPtot_phm, DFaq_phm, DFfed_centre_phm, S0_phm, t_shot_min,
    feed_h, rpm_seed"""
    return float(C()['recipe_ref'][name])


def range_max(name):
    """top of the plant range in plant units (bottom = 0): KCl_phm, seed_ext_phm, DF_shot_phm"""
    return float(C()['plant_range_max'][name])


def T_ref_C():
    return float(C()['T_seed_ref_C'])


def seed_stage_min():
    """start of the feed (min after the start of the batch)"""
    return float(C()['timing']['seed_stage_min'])


def t_end_min():
    """batch time (min): time of the end-of-batch sample at which X_end, Dz_end and PDI_end are measured"""
    return float(C()['timing']['t_end_min'])


def column_aliases():
    """optional map from column names of the private data files to the names used by the code (e.g. -> X_end, Dz_end, PDI_end)"""
    return {k: v for k, v in (C().get('column_aliases', {}) or {}).items() if not k.startswith('_')}


def minor_comonomers():
    """the two minor functional comonomers, coded M3 and M4 in the public code: {'M3': {'column': name of the column in the
    private data files, 'Tg_K': homopolymer Tg (K, Polymer Handbook), 'dH_MJ_per_kg': heat of polymerization}, 'M4': {...}}"""
    return {k: v for k, v in C()['minor_comonomers'].items() if not k.startswith('_')}


def minor_column(code):
    """column of the private data files that holds minor comonomer M3 or M4"""
    return str(minor_comonomers()[code]['column'])


def minor_tg_K(code):
    """homopolymer Tg (K) of minor comonomer M3 or M4"""
    return float(minor_comonomers()[code]['Tg_K'])


def minor_dH_MJ_per_kg(code):
    """heat of polymerization (MJ/kg) of minor comonomer M3 or M4"""
    return float(minor_comonomers()[code]['dH_MJ_per_kg'])


def use_constants(d):
    """use the constants of dict d instead of config/private_constants.json (used by demo_synthetic/, with references = 1)"""
    global _C, _RC
    _C = d; _RC = d.get('recipe_constants')


def spec(name):
    """specification limits: Dz_nm, PDI, eta_mPas, X_pct, coagulum_pct, eta_eval_solids_pct (scalars), solids_pct, pH ([lo, hi])"""
    v = C()['spec'][name]
    return [float(x) for x in v] if isinstance(v, list) else float(v)


_SPEC_UNIT = (('Dz', 'Dz_nm'), ('PDI', 'PDI'), ('visc', 'eta_mPas'), ('eta', 'eta_mPas'), ('lump', 'coagulum_pct'))


def spec_unit(prop):
    """divisor that puts an absolute D_z, PDI, viscosity or lump value - and any error, MAE, RMSE, effect, interval or tolerance
    of it - in specification units (x D_spec, x PDI_spec, x eta_spec, x coagulum limit). Every public table of the scripts uses
    these units, so that no absolute error or effect can be used to back-calculate a specification limit. Returns 1.0 for
    conversion, T_g, pH and dimensionless ratios."""
    for p, k in _SPEC_UNIT:
        if str(prop).startswith(p):
            return spec(k)
    return 1.0


def spec_columns(df, skip=()):
    """divide every D_z, PDI, viscosity or lump column of a result table (name starting with Dz, PDI, visc, eta or lump, e.g.
    Dz_reactor_med, PDI_p95, visc_final_med) by its specification limit; probability columns (P_...) are not touched"""
    df = df.copy()
    for c in df.columns:
        if c in skip or not any(str(c).startswith(p) for p, _ in _SPEC_UNIT): continue
        df[c] = df[c] / spec_unit(c)
    return df


def spec_dict(d):
    """the same for a dict of arrays (keys Dz, PDI, visc, Dz_prod, ... ; other keys unchanged)"""
    return {k: (v / spec_unit(k) if any(str(k).startswith(p) for p, _ in _SPEC_UNIT) else v) for k, v in d.items()}


def param_public(block, name):
    """normalization of one posterior parameter for public tables, the same as frozen_forecast/public_rounded/posterior_draws_csv
    (frozen_forecast/NOTE_ON_NORMALIZATION.md). Returns (public name, shift, factor): public value = (value + shift) * factor; spreads
    (SD, interval width) scale with |factor| only. Parameters that are already dimensionless are returned unchanged."""
    b = str(block)
    if b.startswith('Dz'):
        if name == 'd0': return 'd0_rel_spec', -math.log(spec('Dz_nm')), 1.0
        if name == 'k_KCl': return 'k_KCl_per_range', 0.0, range_max('KCl_phm')
    if b.startswith('PDI'):
        if name == 'p0': return 'p0_rel_spec', -math.log(spec('PDI')), 1.0
        if name == 'b_df': return 'b_df_per_DFaq_ref', 0.0, ref('DFaq_phm')
        if name == 'b_seed': return 'b_seed_per_range', 0.0, 1.0
        if name.startswith('t_shot_'): return name + '_rel', 0.0, 1.0 / ref('t_shot_min')
    if b.startswith('X'):   # conversion block: alpha per coagulum limit, k_c per batch time
        if name == 'alpha': return 'alpha_per_lumps_spec', 0.0, spec('coagulum_pct')
        if name == 'k_c': return 'k_c_per_batch_time', 0.0, t_end_min()
    if b == 'lump':
        if name == 'l0': return 'l0_rel_spec', -math.log(spec('coagulum_pct')), 1.0
        if name == 'l_df': return 'l_df_per_DFaq_ref', 0.0, ref('DFaq_phm')
        if name == 'l_feed': return 'l_feed_per_feed_ref', 0.0, ref('feed_h')
    return name, 0.0, 1.0


def params_public(df, loc_cols=(), spread_cols=(), block_col='block', param_col='param', block=None):
    """apply param_public row by row to a parameter table (location columns shifted and scaled, spread columns scaled)"""
    df = df.copy()
    for i in df.index:
        nm, sh, f = param_public(block if block is not None else df.at[i, block_col], df.at[i, param_col])
        df.at[i, param_col] = nm
        for c in loc_cols:
            if c in df: df.at[i, c] = (df.at[i, c] + sh) * f
        for c in spread_cols:
            if c in df: df.at[i, c] = df.at[i, c] * abs(f)
    return df


def size(name):
    """size-model centring constants: Dz_ref_nm (reference diameter of the seed-count ratio and start value of d0),
    Dz_strip_centre_nm (centring of the stripping-growth block), SC_ref_pct (centring of the mass-balance solids)"""
    return float(C()['size_model'][name])


def seed_d_prior_nm():
    """median of the lognormal prior of the external-seed diameter (literature value 40 nm, Table S2); the demo overrides it
    to stay in its own size unit"""
    return float(C()['size_model'].get('seed_d_prior_median_nm', 40.0))


def t_shot_bounds():
    """lower bound of the latent seed-shot time and floor of sampled shot times, in the plant units of t_shot (key t_shot_bounds)"""
    v = C().get('t_shot_bounds')
    if v is None: _fail('value for t_shot_bounds', PATH)
    return float(v[0]), float(v[1])


def mu_water_seed():
    """water viscosity at the seed-stage conditions, Pa s (key mu_water_seed_Pa_s; scaleup_checks.py)"""
    v = C().get('mu_water_seed_Pa_s')
    if v is None: _fail('value for mu_water_seed_Pa_s', PATH)
    return float(v)


def geometry(scale):
    """vessel geometry and seed-stage settings of scale 'pilot' or 'prod'"""
    return C()['geometry'][scale]


def scale_aliases():
    """optional map from the scale labels used in the private data files to 'pilot' / 'prod'"""
    return {k: v for k, v in (C().get('scale_aliases', {}) or {}).items() if not k.startswith('_')}


def earlier_models_xlsx():
    """optional private workbook with the predictions of the earlier PBE models for the like-for-like comparisons:
    dict(path=..., sheet_v3=..., sheet_original=...) or None (comparisons skipped)"""
    e = C().get('earlier_models_xlsx')
    if not e or not e.get('path'): return None
    p = e['path'] if os.path.isabs(e['path']) else os.path.join(ROOT, e['path'])
    return dict(e, path=p) if os.path.isfile(p) else None


# ------------------------------------------------------------------ normalized levers <-> plant units
# normalized column: (plant column, kind, reference key)
LEVERS = {
    'SP0_rel': ('SP0', 'ratio', 'SP0_phm'),
    'SPaq_rel': ('SPaq', 'ratio', 'SPaq_phm'),
    'DFaq_rel': ('DFaq', 'ratio', 'DFaq_phm'),
    'DF_shot_frac': ('DF_shot', 'range', 'DF_shot_phm'),
    't_shot_rel': ('t_shot', 'ratio', 't_shot_min'),
    'N_seed_rel': ('rpm_seed', 'ratio', 'rpm_seed'),
    'dT_seed_mean20_K': ('dT_seed_mean20', 'dT', None),
    'seed_ext_frac': ('seed_ext', 'range', 'seed_ext_phm'),
    'KCl_frac': ('KCl', 'range', 'KCl_phm'),
    'feed_rel': ('feed_h', 'ratio', 'feed_h'),
}
UNIT = {'ratio': 'x ref', 'range': 'fraction of plant range', 'dT': 'K from T_ref'}


def _round(v):
    try:
        import numpy as np
        return np.round(np.asarray(v, float), 10)
    except Exception:
        return round(float(v), 10)


def to_plant(rel_name, value):
    """normalized value(s) -> (plant column, plant value(s)); rounded to 10 decimals so that e.g. 4/3 x ref gives the plant value"""
    col, kind, key = LEVERS[rel_name]
    if kind == 'ratio': return col, _round(value * ref(key))
    if kind == 'range': return col, _round(value * range_max(key))
    return col, value


def to_rel(rel_name, plant_value):
    col, kind, key = LEVERS[rel_name]
    if kind == 'ratio': return plant_value / ref(key)
    if kind == 'range': return plant_value / range_max(key)
    return plant_value


def set_levers(R, **rel):
    """set plant columns of recipe frame R from normalized levers, e.g. set_levers(R, SP0_rel=4/3, t_shot_rel=4/7, dT_seed_mean20_K=0).
    Setting dT_seed_mean20_K drops kd_seed so that forward.prepare recomputes it."""
    for k, v in rel.items():
        col, pv = to_plant(k, v); R[col] = pv
        if k == 'dT_seed_mean20_K' and 'kd_seed' in R: R.drop(columns=['kd_seed'], inplace=True)
    return R


def rel_frame(R, names=tuple(LEVERS)):
    """normalized lever columns of a recipe frame in plant units"""
    import pandas as pd
    out = pd.DataFrame(index=R.index)
    for k in names:
        col = LEVERS[k][0]
        if col in R: out[k] = to_rel(k, R[col].astype(float))
    return out


# the two recipes of the frozen forecast, normalized (reference recipe = 1; proposed: SP0 4/3, SPaq 0.7, seed shot 4/7 x ref)
PRESENT = dict(SP0_rel=1.0, SPaq_rel=1.0, t_shot_rel=1.0, N_seed_rel=1.0, dT_seed_mean20_K=0.0)
PROPOSED = dict(SP0_rel=4 / 3, SPaq_rel=0.7, t_shot_rel=4 / 7, N_seed_rel=1.0, dT_seed_mean20_K=0.0)


def seed_dt_profiles():
    """logged seed-stage temperature profiles dT = T - T_ref (K) of B7-B11 (key seed_dT_profiles_K)"""
    v = C().get('seed_dT_profiles_K')
    if v is None: _fail('value for seed_dT_profiles_K', PATH)
    return {k: [float(x) for x in vals] for k, vals in v.items()}
