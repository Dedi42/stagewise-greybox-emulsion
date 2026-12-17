"""Validation of the stage-wise grey-box model.
 1. Prediction: nested LOBO (from run_fit.py) vs same-scale mean (LOBO) and, if the optional private workbook of the earlier
    models is configured (private_constants.earlier_models_xlsx), the refitted PBE model v3 (nested LOBO) and the original PBE model.
 2. Direction: for each documented intervention pair, refit without BOTH batches and predict the sign of the change.
 3. Spec classification (LOBO) and 90 % interval coverage; limits = product specification (private constants).
Public tables give D_z and PDI (values, MAE, bands) in specification units, viscosity as median absolute % error and lumps
as MAE on the ln scale; out/lobo_*.csv stay in plant units (private intermediates, not distributed).
 4. External check: B13-B17 (recipes not available; B12 protocol assumed) against the predictive band.
Lever changes are described in normalized units (x ref, fraction of the plant range)."""
import numpy as np, pandas as pd, os, sys
import stage_twin as st, forward as fw, private_constants as pc
OUT = st.HERE + '/out/'
D, Q = st.load(); D.loc[D.batch == 'B8', 'Tg'] = -1.67
NIT = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
SPEC = fw.SPEC(); DZS, PDIS, XS, VS_ = SPEC['Dz_reactor'][1], SPEC['PDI'][1], SPEC['X_end'][0], SPEC['visc_final'][1]
# public tables: D_z and PDI values, errors and bands in specification units (x D_spec, x PDI_spec); viscosity and lumps as
# relative or ln-scale errors. Absolute errors would allow the specification limits to be back-calculated.
EM = pc.earlier_models_xlsx()                       # None: comparisons with the earlier PBE models are skipped
if EM:
    v3 = pd.read_excel(EM['path'], EM['sheet_v3']); v3 = v3[v3.model.str.contains('Mie')]
    jt = pd.read_excel(EM['path'], EM['sheet_original']); jt = jt[jt.t == jt.t.max()]       # end-of-batch rows
else:
    v3 = pd.DataFrame(columns=['batch', 'Dz_p', 'PDI_p']); jt = pd.DataFrame(columns=['B', 'Dz_tw', 'PDI_tw', 'X_tw', 'Dz', 'PDI', 'X'])

def L(name): return pd.read_csv(OUT + f'lobo_{name}.csv')
rows = []
def add(prop, model, n, mae, mape=np.nan, cov=np.nan, acc=np.nan, note=''):
    if n == 0: return
    rows.append(dict(property=prop, model=model, n=n, MAE=mae, MAPE_pct=mape, cover90=cov, spec_acc=acc, note=note))

scale = dict(zip(D.batch, D.scale))
def scale_mean(df, col):
    out = {}
    for b in df.batch:
        o = df[(df.batch != b) & (df.batch.map(scale) == scale[b])][col].dropna()
        out[b] = o.mean() if len(o) else np.nan
    return out

# --- Dz reactor
l = L('Dz_reactor'); y = np.exp(l.y) / DZS; p = np.exp(l.med) / DZS
sm = scale_mean(D, 'Dz_end'); m = l.batch.map(sm) / DZS
spec = lambda v: v <= 1.0
add('Dz_reactor (x D_spec)', 'stage-wise grey-box model', len(l), np.mean(abs(p - y)), 100 * np.mean(abs(p - y) / y), np.mean((l.y >= l.lo) & (l.y <= l.hi)), np.mean(spec(p) == spec(y)))
add('Dz_reactor (x D_spec)', 'same-scale mean', len(l), np.mean(abs(m - y)), 100 * np.mean(abs(m - y) / y), np.nan, np.mean(spec(m) == spec(y)))
vv = l.merge(v3[['batch', 'Dz_p', 'PDI_p']], on='batch', how='inner'); vy, vp = np.exp(vv.y) / DZS, vv.Dz_p / DZS
add('Dz_reactor (x D_spec)', 'PBE model v3, refitted (nested LOBO)', len(vv), np.mean(abs(vp - vy)), 100 * np.mean(abs(vp - vy) / vy), np.nan,
    np.mean(spec(vp) == spec(vy)))
oj = l.merge(jt[['B', 'Dz_tw', 'PDI_tw', 'X_tw']].rename(columns={'B': 'batch'}), on='batch'); oy, op = np.exp(oj.y) / DZS, oj.Dz_tw / DZS
add('Dz_reactor (x D_spec)', 'original PBE model (production only)', len(oj), np.mean(abs(op - oy)), 100 * np.mean(abs(op - oy) / oy),
    np.nan, np.mean(spec(op) == spec(oy)))
# --- PDI (upper limit PDI_spec)
specP = lambda v: v <= 1.0
for nm, lab in [('PDI', 'stage-wise grey-box model'), ('PDI_physscale', 'stage-wise grey-box model, scale via mixing time only')]:
    l = L(nm); y = np.exp(l.y) / PDIS; p = np.exp(l.med) / PDIS
    add('PDI (x PDI_spec)', lab, len(l), np.mean(abs(p - y)), 100 * np.mean(abs(p - y) / y), np.mean((l.y >= l.lo) & (l.y <= l.hi)), np.mean(specP(p) == specP(y)))
    if nm == 'PDI':
        prod = l.batch.str.startswith('B')
        rho = pd.Series(np.asarray(p)[prod.values]).corr(pd.Series(np.asarray(y)[prod.values]), method='spearman') if prod.sum() > 2 else np.nan
        rows[-1]['note'] = f'Spearman production {rho:.2f}; Spearman all {pd.Series(np.asarray(p)).corr(pd.Series(np.asarray(y)), method="spearman"):.2f}'
        lP = l
l = lP; y = np.exp(l.y) / PDIS; m = l.batch.map(scale_mean(D, 'PDI_end')) / PDIS
add('PDI (x PDI_spec)', 'same-scale mean', len(l), np.mean(abs(m - y)), 100 * np.mean(abs(m - y) / y), np.nan, np.mean(specP(m) == specP(y)))
vv = l.merge(v3[['batch', 'PDI_p']], on='batch'); vy, vp = np.exp(vv.y) / PDIS, vv.PDI_p / PDIS
add('PDI (x PDI_spec)', 'PBE model v3, refitted (nested LOBO)', len(vv), np.mean(abs(vp - vy)), 100 * np.mean(abs(vp - vy) / vy), np.nan,
    np.mean(specP(vp) == specP(vy)))
oj = l.merge(jt[['B', 'PDI_tw']].rename(columns={'B': 'batch'}), on='batch'); oy, op = np.exp(oj.y) / PDIS, oj.PDI_tw / PDIS
add('PDI (x PDI_spec)', 'original PBE model (production only)', len(oj), np.mean(abs(op - oy)), 100 * np.mean(abs(op - oy) / oy), np.nan,
    np.mean(specP(op) == specP(oy)))
# --- X
specX = lambda v: v >= XS
l = L('X_end'); y = l.y; p = l.med; m = l.batch.map(scale_mean(D, 'X_end'))
add('X_end (%)', 'stage-wise grey-box model', len(l), np.mean(abs(p - y)), np.nan, np.mean((y >= l.lo) & (y <= l.hi)), np.mean(specX(p) == specX(y)))
add('X_end (%)', 'same-scale mean', len(l), np.mean(abs(m - y)), np.nan, np.nan, np.mean(specX(m) == specX(y)))
oj = l.merge(jt[['B', 'X_tw']].rename(columns={'B': 'batch'}), on='batch')
add('X_end (%)', 'original PBE model (production only)', len(oj), np.mean(abs(oj.X_tw - oj.y)), np.nan, np.nan, np.mean(specX(oj.X_tw) == specX(oj.y)))
# --- lump (pilot)
specL = lambda v: v <= pc.spec('coagulum_pct')
l = L('lump'); y = np.exp(l.y); p = np.exp(l.med)
mm = np.array([np.exp(np.mean(l.y[l.batch != b])) for b in l.batch])
add('lump (pilot)', 'stage-wise grey-box model', len(l), np.mean(abs(np.log(p / y))), np.nan, np.mean((l.y >= l.lo) & (l.y <= l.hi)), np.mean(specL(p) == specL(y)), 'MAE on ln scale')
add('lump (pilot)', 'same-scale mean', len(l), np.mean(abs(np.log(mm / y))), np.nan, np.nan, np.mean(specL(mm) == specL(y)), 'MAE on ln scale')
# --- Tg, pH, viscosity, stripping
for nm, prop, col in [('Tg', 'Tg (C)', 'Tg'), ('pH_AC', 'pH at discharge', 'ac_pH')]:
    l = L(nm); y = l.y; p = l.med; m = l.batch.map(scale_mean(D, col))
    add(prop, 'stage-wise grey-box model', len(l), np.mean(abs(p - y)), np.nan, np.mean((y >= l.lo) & (y <= l.hi)))
    add(prop, 'same-scale mean', len(l), np.mean(abs(m - y)))
    if nm == 'Tg':
        fox = st.TgBlock().fox(D, 0.0)  # plain Fox on the recipe
        tt = D.set_index('batch').loc[l.batch]
        add(prop, 'plain Fox equation (no calibration)', len(l), np.mean(abs(fox[D.batch.isin(l.batch).values] - tt.Tg.values)))
V = pd.read_csv(OUT + 'visc_set.csv'); l = L('visc'); y = np.exp(l.y); p = np.exp(l.med)
Vb = V.copy(); Vb['grp'] = np.where(Vb.solids > 45, 'conc', 'reactor')
mm = []
for b, j in zip(l.batch, l.idx):
    r = Vb[Vb.batch == b].iloc[j]; o = Vb[(Vb.batch != b) & (Vb.grp == r.grp)]
    mm.append(np.exp(np.log(o.visc).mean()))
mm = np.array(mm)
add('viscosity', 'stage-wise grey-box model (Krieger-Dougherty)', len(l), np.median(abs(p - y) / y) * 100, np.nan, np.mean((l.y >= l.lo) & (l.y <= l.hi)), np.mean((p < VS_) == (y < VS_)),
    'MAE column = median abs % error')
add('viscosity', 'same solids-class mean', len(l), np.median(abs(mm - y) / y) * 100, np.nan, np.nan, np.nan, 'MAE column = median abs % error')
l = L('strip'); Sx = Q.pivot_table(index='batch', columns='station', values='Dz')
fin = np.exp(l.y); add('Dz growth reactor->product (ratio)', 'stage-wise grey-box model', len(l), np.mean(abs(np.exp(l.med) - fin)), np.nan, np.mean((l.y >= l.lo) & (l.y <= l.hi)))
add('Dz growth reactor->product (ratio)', 'no growth (ratio 1)', len(l), np.mean(abs(1 - fin)))
T = pd.DataFrame(rows); T.to_csv(OUT + 'validation_summary.csv', index=False)
pd.set_option('display.width', 250); print(T.round(3).to_string(index=False))

# ---------------------------------------------------------------- 2. directional validation
PAIRS = [  # (B, A, property, lever description in normalized units, evidence)
    ('P2', 'P7', 'PDI', 'one-shot SP 1.00 -> 1.33 x ref', 'pilot DOE'),
    ('P3', 'P7', 'PDI', 'fed SP 1.00 -> 1.20 x ref', 'pilot DOE'),
    ('P4', 'P7', 'PDI', 'SP split 1.00/1.00 -> 0.67/1.40 x ref', 'pilot DOE'),
    ('P5', 'P7', 'PDI', 'fed DF +0.86 x ref', 'pilot DOE'),
    ('P6', 'P7', 'PDI', 'fed DF +1.00 x ref', 'pilot'),
    ('P1', 'P7', 'PDI', 'feed time 1.00 -> 1.17 x ref', 'pilot DOE'),
    ('B7', 'B6', 'PDI', 'fed SP 1.30 -> 0.40 x ref, KCl 0 -> 1.00 (fraction of range), cold seed start', 'plant'),
    ('B8', 'B6', 'PDI', 'fed SP 1.30 -> 0.46 x ref, KCl 0 -> 0.50 (fraction of range), cold seed start', 'plant'),
    ('B9', 'B6', 'PDI', 'external seed removed, fed SP 1.30 -> 1.00 x ref', 'plant'),
    ('B11', 'B10', 'PDI', 'seed shot 1.00 -> 0.64 x ref, agitation 0.71 x ref, DF shots', 'plant'),
    ('B8', 'B7', 'PDI', 'seed shot 0.57 -> 1.07 x ref, KCl 1.00 -> 0.50 (fraction of range)', 'plant'),
    ('B12', 'B11', 'PDI', 'seed-stage agitation 0.71 -> 1.00 x ref (same recipe)', 'plant'),
    ('P2', 'P4', 'Dz', 'one-shot SP 0.67 -> 1.33 x ref', 'pilot DOE'),
    ('B9', 'B6', 'Dz', 'external seed removed', 'plant'),
    ('B8', 'B7', 'Dz', 'KCl 1.00 -> 0.50 (fraction of range)', 'plant'),
    ('P1', 'P7', 'X', 'feed time 1.00 -> 1.17 x ref', 'pilot DOE'),
    ('P4', 'P7', 'X', 'SP split 1.00/1.00 -> 0.67/1.40 x ref', 'pilot DOE'),
    ('P5', 'P7', 'X', 'fed DF +0.86 x ref', 'pilot DOE'),
    ('P4', 'P3', 'lump', 'one-shot SP 1.00 -> 0.67 x ref (fed SP 1.20 -> 1.40 x ref)', 'pilot DOE'),
    ('P5', 'P3', 'lump', 'fed DF +0.86 x ref, fed SP 1.20 -> 1.00 x ref', 'pilot DOE'),
    ('P1', 'P3', 'lump', 'feed time 1.17 x ref, fed SP 1.20 -> 1.00 x ref', 'pilot DOE'),
    ('P2', 'P3', 'lump', 'SP split 1.00/1.20 -> 1.33/1.00 x ref', 'pilot DOE'),
]
NOISE = dict(PDI=0.25, Dz=0.04, X=1.0, lump=0.7)    # |ln ratio| (PDI, Dz, lump) or points (X) treated as within replicate scatter
obs_col = dict(PDI='PDI_end', Dz='Dz_end', X='X_end', lump='lump_pct')
dirs = []
v3m = dict(zip(v3.batch, zip(v3.Dz_p, v3.PDI_p)))
ojm = dict(zip(jt.B, zip(jt.Dz_tw, jt.PDI_tw, jt.X_tw)))
for bB, bA, prop, lever, ev in PAIRS:
    tr = D[~D.batch.isin([bA, bB])].reset_index(drop=True); te = D[D.batch.isin([bA, bB])].set_index('batch').loc[[bA, bB]].reset_index()
    if prop == 'PDI': blk = st.PDIBlock(tr, True).fit(tr, n=NIT, seed=11); zz = te
    elif prop == 'Dz': blk = st.DzBlock().fit(tr, n=NIT, seed=12); zz = te
    elif prop == 'lump':
        trp = tr[tr.pilot == 1].reset_index(drop=True); blk = st.LumpBlock().fit(trp, n=NIT, seed=13); zz = te
    else:
        trp = tr[tr.pilot == 1].reset_index(drop=True); lb = st.LumpBlock().fit(trp, n=NIT, seed=14)
        te2 = te.copy(); te2['lump_pct'] = np.nan
        blk = st.XBlock(lump=lb).fit(tr, n=NIT, seed=15); zz = te2
    z = blk.predict(zz, sigma=False); d = z[:, 1] - z[:, 0]                       # mean response (parameter uncertainty only)
    zp = blk.predict(zz, sigma=True, rng=np.random.default_rng(7)); dp = zp[:, 1] - zp[:, 0]   # predictive: adds batch-to-batch noise
    yA, yB = te[obs_col[prop]].values
    dobs = (yB - yA) if prop == 'X' else np.log(yB / yA)
    above = abs(dobs) > NOISE[prop]
    pdir = np.mean(dp > 0); pmean = np.mean(d > 0)
    r = dict(pair=f'{bB} vs {bA}', property=prop, lever=lever, evidence=ev, obs_change=dobs, above_noise=above,
             pred_median=np.median(d), P_increase=pdir, P_increase_mean=pmean, sign_ok=np.sign(np.median(d)) == np.sign(dobs))
    if prop in ('PDI', 'Dz') and bA in v3m and bB in v3m:
        k = 1 if prop == 'PDI' else 0
        r['v3_sign_ok'] = np.sign(np.log(v3m[bB][k] / v3m[bA][k])) == np.sign(dobs)
    if bA in ojm and bB in ojm and prop in ('PDI', 'Dz', 'X'):
        k = dict(Dz=0, PDI=1, X=2)[prop]; dd = ojm[bB][k] - ojm[bA][k]
        r['orig_sign_ok'] = np.sign(dd) == np.sign(dobs)
    dirs.append(r); print(r)
Dd = pd.DataFrame(dirs); Dd.to_csv(OUT + 'directional.csv', index=False)
print(Dd.round(3).to_string(index=False))
a = Dd[Dd.above_noise]
Dd['sign_ok'] = Dd.sign_ok.astype(bool); a = Dd[Dd.above_noise.astype(bool)]
print('sign correct, all pairs:', Dd.sign_ok.mean().round(2), f'({Dd.sign_ok.sum()}/{len(Dd)});  above-noise pairs:', a.sign_ok.mean().round(2), f'({a.sign_ok.sum()}/{len(a)})')
for c in ['v3_sign_ok', 'orig_sign_ok']:
    if c in Dd:
        s = Dd[c].dropna().astype(bool); sa = a[c].dropna().astype(bool); print(c, f'{int(s.sum())}/{len(s)}; above noise {int(sa.sum())}/{len(sa)}')

# ---------------------------------------------------------------- 4. external check B13-B17 (B12 protocol, t_shot unknown)
B = fw.load_blocks(D=D)
R = D[D.batch == 'B12'].copy(); R['t_shot'] = np.nan; R['batch'] = 'REF'
o = fw.simulate(B, R)
EXT = ['B13', 'B14', 'B15', 'B16', 'B17']
if len(jt):
    ext = jt[jt.B.isin(EXT)][['B', 'Dz', 'PDI', 'X']].copy()
else:                                               # measured end-of-batch values of the later batches (private, out/)
    ext = pd.read_csv(OUT + 'external_B13_B18.csv')[['B', 'Dz', 'PDI', 'X']]; ext = ext[ext.B.isin(EXT)].copy()
ext['Dz'] = ext.Dz / DZS; ext['PDI'] = ext.PDI / PDIS            # specification units (x D_spec, x PDI_spec); X in %
band = {k: np.percentile(o[k][:, 0] / pc.spec_unit(k), [5, 50, 95]) for k in ['Dz_reactor', 'PDI', 'X_end']}
ext['Dz_in90'] = ext.Dz.between(*band['Dz_reactor'][[0, 2]]); ext['PDI_in90'] = ext.PDI.between(*band['PDI'][[0, 2]]); ext['X_in90'] = ext.X.between(*band['X_end'][[0, 2]])
print('B13-B17 band (5/50/95):', {k: np.round(v, 3) for k, v in band.items()}); print(ext.to_string(index=False))
ext.to_csv(OUT + 'external_B13_B17.csv', index=False)
pd.DataFrame(band).to_csv(OUT + 'external_band.csv', index=False)
