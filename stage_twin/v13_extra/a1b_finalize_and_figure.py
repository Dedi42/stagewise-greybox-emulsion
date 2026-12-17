"""Finalise analyses 1 and 2: replace the undefined raw prior-only D_z rows (flat prior on d0, see a0_prior_only_dz.py) by the
d0-pinned prior-only D_z, recompute fold metrics / summaries, and draw the learning-curve figure.
Figure: 7 in x 2.4 in, panels (a) D_z, (b) PDI, (c) X; y = median over repeats of MAE / MAE(same-scale mean); grey-box model navy with IQR band,
comparators grey.  Outputs (overwrite only the v13_extra files written by a1/a2):
a1_learning_curve_pred.csv, a1_learning_curve_folds.csv, a1_learning_curve_summary.csv, a2_transfer_pred.csv, a2_transfer_summary.csv,
fig_a1_learning_curve.png/.tif"""
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import *
from figstyle import style, NAVY, save

pin = pd.read_csv(OUTX + 'a0_prior_only_dz_pinned_pred.csv').set_index('batch')

def fix(P):
    m = (P.model == 'prior-only grey-box model') & (P.prop == 'Dz')
    if 'note' not in P: P['note'] = ''
    if not P.loc[m, 'note'].eq('d0 pinned ln D_ref').all():         # all tables in specification units (x D_spec, x PDI_spec)
        P.loc[m, 'pred'] = P.loc[m, 'batch'].map(pin.pred).values; P.loc[m, 'lo'] = P.loc[m, 'batch'].map(pin.lo).values
        P.loc[m, 'hi'] = P.loc[m, 'batch'].map(pin.hi).values; P.loc[m, 'note'] = 'd0 pinned ln D_ref'
    P['abs_err'] = (P.pred - P.y).abs()
    return P

# ---------------- analysis 1
P = fix(pd.read_csv(OUTX + 'a1_learning_curve_pred.csv')); P.to_csv(OUTX + 'a1_learning_curve_pred.csv', index=False)
P['inb'] = (P.y >= P.lo) & (P.y <= P.hi)
F = P.groupby(['n_train', 'rep', 'prop', 'model']).agg(MAE=('abs_err', 'mean'), n_test=('abs_err', 'size'), any_fallback=('fallback', 'any')).reset_index()
cov = P[P.model.str.contains('grey-box')].groupby(['n_train', 'rep', 'prop', 'model']).inb.mean().rename('cover90').reset_index()
F = F.merge(cov, how='left')
base = F[F.model == 'same-scale mean'].set_index(['n_train', 'rep', 'prop']).MAE
F['ratio'] = F.MAE / F.set_index(['n_train', 'rep', 'prop']).index.map(base).values
F.to_csv(OUTX + 'a1_learning_curve_folds.csv', index=False)
S = F.groupby(['prop', 'model', 'n_train']).agg(MAE_mean=('MAE', 'mean'), MAE_median=('MAE', 'median'), ratio_median=('ratio', 'median'),
                                                ratio_q25=('ratio', lambda r: r.quantile(.25)), ratio_q75=('ratio', lambda r: r.quantile(.75)),
                                                frac_better_than_mean=('ratio', lambda r: float((r < 1).mean())), cover90=('cover90', 'mean'),
                                                n_folds=('MAE', 'size'), folds_with_fallback=('any_fallback', 'sum')).reset_index()
bm = S[S.model == 'same-scale mean'].set_index(['prop', 'n_train']).MAE_mean
S['ratio_of_mean_MAE'] = S.MAE_mean / S.set_index(['prop', 'n_train']).index.map(bm).values
S['note'] = np.where((S.model == 'prior-only grey-box model') & (S.prop == 'Dz'), 'd0 pinned at ln D_ref (d0 has no prior in the code)', '')
S.to_csv(OUTX + 'a1_learning_curve_summary.csv', index=False)
pd.set_option('display.width', 250)
print(S[S.model == 'prior-only grey-box model'].round(4).to_string(index=False))

# ---------------- analysis 2
P2 = fix(pd.read_csv(OUTX + 'a2_transfer_pred.csv')); P2['in90'] = (P2.y >= P2.lo) & (P2.y <= P2.hi)
P2.to_csv(OUTX + 'a2_transfer_pred.csv', index=False)
rows = []
for (k, prop, m), g in P2.groupby(['k', 'prop', 'model']):
    r = dict(k=k, prop=prop, model=m, flag=bool(g.flag.any()))
    for lab, gg in [('all', g), ('rest', g[g.group == 'B6-B12 rest']), ('ext', g[g.group == 'B13-B18'])]:
        r[f'MAE_{lab}'] = gg.abs_err.mean(); r[f'cover90_{lab}'] = gg.in90.mean(); r[f'n_{lab}'] = len(gg)
    rows.append(r)
S2 = pd.DataFrame(rows)
b = S2[S2.model == 'same-scale mean'].set_index(['k', 'prop']).MAE_all
S2['ratio_all_to_mean'] = S2.MAE_all / S2.set_index(['k', 'prop']).index.map(b).values
S2['note'] = np.where((S2.model == 'prior-only grey-box model') & (S2.prop == 'Dz'), 'd0 pinned at ln D_ref', '')
S2.loc[(S2.model == 'same-scale mean') & S2.flag, 'note'] = 'k=0: pilot mean (no production training batch); k<=1: interval from pooled training SD'
S2.to_csv(OUTX + 'a2_transfer_summary.csv', index=False)
print(S2[S2.model == 'prior-only grey-box model'].round(4).to_string(index=False))

# ---------------- figure
style()
ORDER = [('grey-box model (calibrated)', 'Grey-box model (calibrated)', dict(color=NAVY, marker='o', ls='-', lw=1.4, ms=3.5, zorder=5)),
         ('prior-only grey-box model', 'Grey-box model, prior only', dict(color=NAVY, marker='o', mfc='white', ls='--', lw=1.0, ms=3.2, zorder=4)),
         ('ridge, 12 raw inputs', 'Ridge, raw inputs', dict(color='#4D4D4D', marker='s', ls='-', lw=0.9, ms=2.8)),
         ('ridge, mechanistic states', 'Ridge, mech. states', dict(color='#8C8C8C', marker='^', ls='-', lw=0.9, ms=3.0)),
         ('NN ensemble', 'NN ensemble', dict(color='#A6A6A6', marker='D', ls=':', lw=0.9, ms=2.6))]
fig, axs = plt.subplots(1, 3, figsize=(7, 2.4))
for ax, (prop, lab), L in zip(axs, [('Dz', r'$D_z$'), ('PDI', 'PDI'), ('X', r'Conversion $X$')], 'abc'):
    ax.axhline(1, color='#7F7F7F', lw=0.8, ls='-', zorder=1)
    for m, ml, kw in ORDER:
        g = S[(S.prop == prop) & (S.model == m)].sort_values('n_train')
        if m == 'grey-box model (calibrated)':
            ax.fill_between(g.n_train, g.ratio_q25, g.ratio_q75, color=NAVY, alpha=0.15, lw=0, zorder=2)
        ax.plot(g.n_train, g.ratio_median, label=ml, **kw)
    ax.set_xticks([2, 4, 6, 8, 10, 12, 13]); ax.set_xlim(1.5, 13.5); ax.set_xlabel(r'Calibration batches, $n_{\rm train}$')
    ax.set_ylim(0.3, 1.9)
    ax.text(0.03, 0.96, f'({L}) {lab}', transform=ax.transAxes, ha='left', va='top', fontsize=8)
axs[0].set_ylabel('MAE / MAE(same-scale mean)')
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=2.2, columnspacing=1.2)
fig.tight_layout(pad=0.3, w_pad=0.8, rect=(0, 0, 1, 0.92)); save(fig, OUTX + 'fig_a1_learning_curve')
print('figure saved')
