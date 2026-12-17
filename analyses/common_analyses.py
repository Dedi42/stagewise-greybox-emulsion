"""Shared paths and helpers of the additional analyses in analyses/ (normalized public copies).

Paths are relative to the package: the stage-wise grey-box model code is in ../stage_twin, its private intermediate files
(plant units, not distributed) in ../stage_twin/out (or $STAGE_TWIN_OUT), and the results of these scripts are written to
analyses/out (or $ANALYSES_OUT). Every confidential value (reference recipe, plant ranges, specification limits, batch
time, reference seed temperature) is read at run time from config/private_constants.json through
stage_twin/private_constants.py (pc.*); the recipe grid is stated in normalized levels (x ref, dT in K), as in the article.
"""
import os, sys, hashlib, itertools
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TW = ROOT / 'stage_twin'
sys.path.insert(0, str(TW))
import numpy as np, pandas as pd                       # noqa: E402
import private_constants as pc                         # noqa: E402
import stage_twin as st                                # noqa: E402
import forward as fw                                   # noqa: E402

OUT = Path(os.environ.get('STAGE_TWIN_OUT', str(TW / 'out')))     # private intermediate files of stage_twin/ (plant units)
RES = Path(os.environ.get('ANALYSES_OUT', str(HERE / 'out')))      # outputs of these scripts (normalized)
RES.mkdir(parents=True, exist_ok=True)

# private input files written by the private preprocessing (plant units, not distributed)
INPROCESS = OUT / os.environ.get('INPROCESS_FILE', 'inprocess_prod_verified.csv')   # columns batch, t (min), Dz, conv (production)
EXTERNAL = OUT / 'external_B13_B18.csv'                 # blind batches: measured values, logged seed-shot time and temperature
POSTERIORS = OUT / 'posteriors.pkl'                     # frozen posterior (withheld; rounded draws in frozen_forecast/public_rounded/)
FROZEN_SHA_PREFIX = 'db3f4f85c17354ad'


def check_frozen(path=POSTERIORS):
    """the frozen posterior file must be the hash-locked one quoted in the article. posteriors.pkl is in plant units and is not
    deposited; its draws are given in normalized units, rounded, in frozen_forecast/public_rounded/posterior_draws_csv/ (pH and
    viscosity blocks withheld). The scripts read the withheld file itself, never the public copies."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f'{path}: the frozen posterior file is withheld (plant units); see frozen_forecast/NOTE_ON_NORMALIZATION.md')
    h = hashlib.sha256(open(path, 'rb').read()).hexdigest()
    assert h.startswith(FROZEN_SHA_PREFIX), f'posterior SHA-256 mismatch: {h[:16]}'
    return h


# ------------------------------------------------------------------ recipe grid of the recipe guide (design.py), normalized
LEV = ['SP0_rel', 'SPaq_rel', 't_shot_rel', 'N_seed_rel', 'dT_seed_mean20_K']
LV = [[2 / 3, 1.0, 4 / 3], [0.4, 0.7, 1.0, 1.3], [4 / 7, 6 / 7, 1.0, 8 / 7], [5 / 7, 1.0], [-4.0, 0.0]]
GRID = list(itertools.product(*LV))                     # 192 recipes, same order as design.py
PRESENT = (1.0, 1.0, 1.0, 1.0, 0.0)                     # reference recipe (B12 protocol)
PROPOSED = (4 / 3, 0.7, 4 / 7, 1.0, 0.0)                # proposed recipe of the frozen forecast
# one-variable-at-a-time moves of plant practice (index into LEV, level): shorter shot, more one-shot SP, less fed SP,
# slower agitation, colder seed start
OVAT = [(2, 4 / 7), (0, 4 / 3), (1, 0.7), (3, 5 / 7), (4, -4.0)]


def ref_row(D):
    """the B12 protocol with the reference seed-shot time (as design.py)"""
    ref = D[D.batch == 'B12'].copy(); ref['batch'] = 'REF'; pc.set_levers(ref, t_shot_rel=1.0)
    return ref


def recipe_frame(D, rows):
    """plant-unit recipe frame for normalized grid rows (tuples in the order of LEV), prepared for the blocks"""
    A = np.array(rows, float); ref = ref_row(D)
    R = pd.concat([ref] * len(A), ignore_index=True)
    pc.set_levers(R, **{k: A[:, j] for j, k in enumerate(LEV)})
    R = fw.prepare(R.drop(columns=['kd_seed'], errors='ignore')); R['lump_pct'] = np.nan
    return R


def grid_keys(R):
    """normalized lever columns of a prepared recipe frame (x ref; dT in K), rounded for matching"""
    return pc.rel_frame(R, LEV).round(4).reset_index(drop=True)


def p4_lookup(K):
    """P4 (all four items) of the recipe guide (stage_twin/out/design_grid_prod.csv, written by design.py) for normalized keys K"""
    G = pd.read_csv(OUT / 'design_grid_prod.csv')
    G = G.assign(**{c: G[c].round(4) for c in LEV})
    return K[LEV].round(4).merge(G[LEV + ['P_joint']], on=LEV, how='left').P_joint.values


def limits():
    """the three reactor items on the model scale: ln D_z <= ln D_spec, ln PDI <= ln PDI_spec, X >= X_spec"""
    return {'Dz': ('le', np.log(pc.spec('Dz_nm'))), 'PDI': ('le', np.log(pc.spec('PDI'))), 'X': ('ge', pc.spec('X_pct'))}


def external_frame():
    """blind batches B13-B18 (private file, plant units): measured end-of-batch values, logged seed-shot time and seed
    temperature, frozen predictions"""
    return pd.read_csv(EXTERNAL)


def dT_logged(T_abs):
    """logged absolute seed temperature (private file) -> dT (K) from the reference seed temperature"""
    return np.asarray(T_abs, float) - pc.T_ref_C()


def inprocess_pivot():
    """production in-process D_z and conversion against the fraction of the batch time (0.1, 0.2, 0.4, 0.6, 1.0)"""
    V = pd.read_csv(INPROCESS)
    V['tf'] = (V.t / pc.t_end_min()).round(2)
    return V, V.pivot_table(index='batch', columns='tf', values=['Dz', 'conv'])


def wp_per_conv(tf):
    """polymer mass fraction of the latex per unit conversion at the fraction tf of the batch time (recipe constant;
    private constants key inprocess_wp_per_conv)"""
    d = pc.C()['inprocess_wp_per_conv']
    return float(d[f'{tf:.1f}'])


def spec_units(prop):
    """divisor that puts an absolute D_z / PDI value (or error) in specification units; 1 for X"""
    return pc.spec_unit(prop)
