"""Analysis 3 - robustness of the forecast for the proposed recipe.
Present recipe: one-shot SP / fed SP / seed shot 1.00 / 1.00 / 1.00 x ref; proposed: 1.33 / 0.70 / 0.57 x ref (reference agitation and
seed temperature, B12 protocol). Items exactly as out/seq_update_items.csv (external_scores.py): D_z,reactor <= D_spec, PDI <= PDI_spec,
X_end >= X_spec, product viscosity <= eta_spec (product specification, private constants),
predictive draws (noise=True); P(all four) = fraction of joint draws meeting all four.  The 192-recipe guide grid is the grid of design.py.
 (a) winner's curse: frozen posterior, the 192 grid simulated once (forward.simulate, seed 21); the 1400 joint draws are split at random
     into halves A/B (200 splits, rng seed 3); the grid is ranked on A, and the A-winner and the proposed recipe are scored on B.
 (b) prior scenarios of Table S8 (prior_sens.py): baseline, prior SD x2, no sign constraints, SD x2 + no signs.  The blocks refitted by
     prior_sens.py (D_z, PDI, lump, visc, X) plus the stripping block are refitted on the 14 calibration batches (NIT iterations, seed 11);
     Tg and pH stay frozen (they do not enter the four items).
 (c) structural variants present in the code: PDI_physscale (pilot offset removed, scale only through the blend time; posterior in
     out/posteriors.pkl). A variant without the blend-time index does not exist in the code base and is not run.
 (d) prior-only model: every block used by the four items fitted with its targets masked (prior samples, seed 77).
Outputs: out/v13_extra/a3_*.csv"""
import sys, itertools, pickle
from multiprocessing import Pool
from common import *

NIT = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
D, Q = load_cal()
V = pd.read_csv(OUT0 + 'visc_set.csv')
QCall = Q.pivot_table(index='batch', columns='station', values='Dz')           # stripping set exactly as run_fit.py
Sx = pd.DataFrame({'batch': QCall.index, 'Dz_AC': QCall['AC'].values, 'Dz_FP': QCall['FP'].values, 'Dz_DO': QCall['DO'].values})
Sx = Sx[Sx.Dz_AC.notna() & (Sx.Dz_FP.notna() | Sx.Dz_DO.notna()) & (Sx.batch != 'B2')].reset_index(drop=True)
LEV = ['SP0_rel', 'SPaq_rel', 't_shot_rel', 'N_seed_rel', 'dT_seed_mean20_K']   # normalized grid levers (design.py)


def grid_rows():
    """the 192-recipe grid of design.py (plant units for the model; normalized lever columns LEV added for reporting)"""
    import design
    R, G = design.grid_rows(D)
    for k in LEV: R[k] = G[k].values
    return R


def two_rows():
    Rr = pd.concat([D[D.batch == 'B12'].copy()] * 2, ignore_index=True)
    return pc.set_levers(Rr, **{k: np.array([pc.PRESENT[k], pc.PROPOSED[k]]) for k in pc.PRESENT})


def is_recipe(G, rec):
    """rows of a frame with normalized lever columns that match recipe dict rec (pc.PRESENT / pc.PROPOSED)"""
    m = np.ones(len(G), bool)
    for k, v in rec.items(): m &= np.isclose(G[k].values.astype(float), v)
    return m


def items(o):
    n = min(len(o[k]) for k in ['Dz_reactor', 'PDI', 'X_end', 'visc_final'])
    S = fw.SPEC()
    a = o['Dz_reactor'][:n] <= S['Dz_reactor'][1]; b = o['PDI'][:n] <= S['PDI'][1]; c = o['X_end'][:n] >= S['X_end'][0]
    v = o['visc_final'][:n] <= S['visc_final'][1]
    return a, b, c, v, a & b & c & v


def item_table(B, label):
    a, b, c, v, j = items(fw.simulate(B, two_rows(), noise=True, seed=21))
    n = len(j); out = []
    for i, rec in enumerate(['present', 'proposed']):
        out.append(dict(model=label, recipe=rec, P_Dz=a[:, i].mean(), P_PDI=b[:, i].mean(), P_X=c[:, i].mean(), P_visc=v[:, i].mean(),
                        P_all4=j[:, i].mean(), MCSE=np.sqrt(j[:, i].mean() * (1 - j[:, i].mean()) / n), draws=n))
    return out


def grid_rank(B, label, G):
    j = items(fw.simulate(B, G, noise=True, seed=21))[-1]; p = j.mean(0)
    res = G[LEV].copy(); res['P_all4'] = p; res['model'] = label
    res['rank'] = res.P_all4.rank(ascending=False, method='min').astype(int)
    return res


def refit(scn):
    lab, sc, sign = scn
    st.SD_SCALE, st.SIGN = sc, sign
    f = {}
    f['Dz'] = st.DzBlock().fit(D, n=NIT, seed=11); f['PDI'] = st.PDIBlock(D, True).fit(D, n=NIT, seed=11)
    f['lump'] = st.LumpBlock().fit(D[D.pilot == 1].reset_index(drop=True), n=NIT, seed=11)
    f['visc'] = st.ViscBlock().fit(V, n=NIT, seed=11); f['strip'] = st.StripBlock().fit(Sx, n=NIT, seed=11)
    f['X'] = st.XBlock(lump=f['lump']).fit(D, n=NIT, seed=11)
    acc = {k: b.acc for k, b in f.items()}
    st.SD_SCALE, st.SIGN = 1.0, True
    return lab, {k: (b.names, b.chain) for k, b in f.items()}, acc


def prior_only():
    Dm = D.copy()
    for c in ['Dz_end', 'PDI_end', 'X_end', 'lump_pct']: Dm[c] = np.nan
    Vm = V.copy(); Vm['visc'] = np.nan; Sm = Sx.copy(); Sm['Dz_FP'] = np.nan; Sm['Dz_DO'] = np.nan
    f = {}
    f['Dz'] = st.DzBlock().fit(Dm, n=NIT, seed=77); f['PDI'] = st.PDIBlock(Dm, True).fit(Dm, n=NIT, seed=78)
    f['lump'] = st.LumpBlock().fit(Dm[Dm.pilot == 1].reset_index(drop=True), n=NIT, seed=79)
    f['visc'] = st.ViscBlock().fit(Vm, n=NIT, seed=80); f['strip'] = st.StripBlock().fit(Sm, n=NIT, seed=81)
    f['X'] = st.XBlock(lump=f['lump']).fit(Dm, n=NIT, seed=82)
    return 'prior-only', {k: (b.names, b.chain) for k, b in f.items()}, {k: b.acc for k, b in f.items()}


def assemble(chains):
    """frozen block set with the refitted chains substituted (Tg and pH frozen)"""
    B = fw.load_blocks(D=D)
    for k, (nm, ch) in chains.items():
        if k == 'X':
            xb = st.XBlock(lump=B['lump']); xb.names, xb.chain = nm, ch; B['X'] = xb
        else:
            B[k].names, B[k].chain = nm, ch
    B['X'].lump = B['lump']
    n = min(len(B[k].chain) for k in ['Dz', 'PDI', 'X', 'visc', 'strip'])
    return B


def task(which):
    return prior_only() if which == 'prior' else refit(which)


if __name__ == '__main__':
    G = grid_rows(); is_prop = is_recipe(G, pc.PROPOSED); is_pres = is_recipe(G, pc.PRESENT)
    ip, ir = int(np.where(is_prop)[0][0]), int(np.where(is_pres)[0][0])
    # ---------------- (a) winner's curse on the frozen posterior
    B0 = fw.load_blocks(D=D)
    J = items(fw.simulate(B0, G, noise=True, seed=21))[-1].astype(float)        # draws x 192
    n = len(J); rng = np.random.default_rng(3); rows = []
    for s in range(200):
        perm = rng.permutation(n); A, Bh = perm[: n // 2], perm[n // 2:]
        pA, pB = J[A].mean(0), J[Bh].mean(0); w = int(np.argmax(pA))
        rows.append(dict(split=s, winner_idx=w, winner=' / '.join(f'{v:.2f}' for v in G.loc[w, LEV]), winner_is_proposed=w == ip,
                         P_winner_A=pA[w], P_winner_B=pB[w], P_proposed_A=pA[ip], P_proposed_B=pB[ip], P_present_A=pA[ir], P_present_B=pB[ir],
                         rank_proposed_B=int((pB > pB[ip]).sum() + 1), best_B=pB.max(), optimism_winner=pA[w] - pB[w]))
    W = pd.DataFrame(rows); W.to_csv(OUTX + 'a3a_winners_curse_splits.csv', index=False)
    full = J.mean(0)
    Wsum = dict(splits=len(W), draws_total=n, draws_per_half=n // 2, P_proposed_full=full[ip], P_present_full=full[ir], rank_proposed_full=int((full > full[ip]).sum() + 1),
                top_full=' / '.join(f'{v:.2f}' for v in G.loc[int(np.argmax(full)), LEV]), P_top_full=full.max(),
                P_winner_A_mean=W.P_winner_A.mean(), P_winner_B_mean=W.P_winner_B.mean(), P_winner_B_p05=W.P_winner_B.quantile(.05), P_winner_B_p95=W.P_winner_B.quantile(.95),
                optimism_mean=W.optimism_winner.mean(), P_proposed_B_mean=W.P_proposed_B.mean(), P_proposed_B_p05=W.P_proposed_B.quantile(.05),
                P_proposed_B_p95=W.P_proposed_B.quantile(.95), P_present_B_mean=W.P_present_B.mean(),
                frac_winner_is_proposed=W.winner_is_proposed.mean(), frac_proposed_top3_on_B=(W.rank_proposed_B <= 3).mean(),
                median_rank_proposed_B=W.rank_proposed_B.median(), distinct_winners=W.winner.nunique(),
                min_P_B_present_minus_proposed=(W.P_present_B - W.P_proposed_B).max())
    pd.DataFrame([Wsum]).to_csv(OUTX + 'a3a_winners_curse_summary.csv', index=False)
    W.winner.value_counts().rename_axis('winner (SP0/SPaq/t_shot/N_seed x ref; dT K)').reset_index(name='count').to_csv(OUTX + 'a3a_winners_curse_winner_counts.csv', index=False)
    print(pd.Series(Wsum).to_string()); print(W.winner.value_counts().head(8).to_string(), flush=True)
    # ---------------- (b) + (d) refits in parallel
    scen = [('baseline', 1.0, True), ('prior SD x2', 2.0, True), ('no sign constraints', 1.0, False), ('SD x2, no signs', 2.0, False), 'prior']
    with Pool(5) as pool: fitted = pool.map(task, scen)
    pickle.dump({lab: ch for lab, ch, _ in fitted}, open(OUTX + 'a3_refit_chains.pkl', 'wb'))
    pd.DataFrame([dict(scenario=lab, block=k, acc=a) for lab, _, ac in fitted for k, a in ac.items()]).to_csv(OUTX + 'a3_refit_acceptance.csv', index=False)
    IT, GR = [], []
    IT += item_table(B0, 'frozen posterior (reproduces seq_update_items.csv)'); GR.append(grid_rank(B0, 'frozen posterior', G))
    for lab, ch, _ in fitted:
        B = assemble(ch); nm = 'prior-only model' if lab == 'prior-only' else f'prior scenario: {lab}'
        IT += item_table(B, nm); GR.append(grid_rank(B, nm, G))
    # ---------------- (c) PDI_physscale structural variant
    P = pickle.load(open(OUT0 + 'posteriors.pkl', 'rb'))
    Bp = fw.load_blocks(D=D); pb = st.PDIBlock(D, free_scale=False); pb.names, pb.chain = P['PDI_physscale']; Bp['PDI'] = pb
    IT += item_table(Bp, 'structural: PDI_physscale'); GR.append(grid_rank(Bp, 'structural: PDI_physscale', G))
    T = pd.DataFrame(IT); T.to_csv(OUTX + 'a3bcd_items_present_proposed.csv', index=False)
    GG = pd.concat(GR, ignore_index=True); GG.to_csv(OUTX + 'a3bcd_grid_P_all4.csv', index=False)
    top = []
    for m, g in GG.groupby('model', sort=False):
        g = g.sort_values('P_all4', ascending=False); t1 = g.iloc[0]
        pr = g[is_recipe(g, pc.PROPOSED)].iloc[0]
        ps = g[is_recipe(g, pc.PRESENT)].iloc[0]
        top.append(dict(model=m, top_recipe=' / '.join(f'{t1[c]:.2f}' for c in LEV), P_top=t1.P_all4, rank_proposed=int(pr['rank']), P_proposed_grid=pr.P_all4,
                        rank_present=int(ps['rank']), P_present_grid=ps.P_all4, top5=' | '.join(' / '.join(f'{r[c]:.2f}' for c in LEV) for _, r in g.head(5).iterrows())))
    TP = pd.DataFrame(top); TP.to_csv(OUTX + 'a3bcd_grid_top.csv', index=False)
    pd.set_option('display.width', 260); pd.set_option('display.max_colwidth', 120)
    print(T.round(3).to_string(index=False)); print(TP.drop(columns='top5').round(3).to_string(index=False))
