"""Part C: GA optimisation of the RSM surrogate, direct-model verification, adaptive refinement,
HRSG-limit sensitivity (600/650/700 C) and bi-objective Pareto front (eta_cc vs Wnet).
Needs: plant_model.py and test_designs_500.csv (from partB) in the same folder.   Run: python step2_find_best_design.py"""
import numpy as np, pandas as pd, itertools
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import qmc
from pymoo.core.problem import Problem
from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from plant_model import plant

SEED = 42
NAMES = ['rp', 'TIT', 'Ps', 'Ts', 'Pcond']
LO = np.array([8, 1200, 10, 500, 0.05]); HI = np.array([30, 1500, 60, 900, 0.15])
MARG = ['T4', 'stack', 'pinch', 'quality', 'approach', 'phi', 'superheat']      # TIT margin is never binding (<=1500 K)
ACTIVE_TOL = dict(T4=5, stack=5, pinch=5, quality=0.01, approach=5, phi=0.01, superheat=5)
T4_BASE_K = 650+273.15
BUF = dict(T4=3, stack=3, pinch=3, quality=0.006, approach=3, phi=0.002, superheat=1)   # surrogate-error safety margins

# ---------- quadratic RSM (numpy least squares on coded variables) ----------
def feats(X):
    C = 2*(np.atleast_2d(X)-LO)/(HI-LO)-1
    cols = [np.ones(len(C))]+[C[:, i] for i in range(5)]+[C[:, i]*C[:, j] for i, j in itertools.combinations(range(5), 2)]+[C[:, i]**2 for i in range(5)]
    return np.column_stack(cols)

def fit(df):
    S = {}
    for t, col in [('eta', 'eta'), ('Wnet', 'Wnet')]+[(m, 'm_'+m) for m in MARG]:
        d = df.dropna(subset=[col]); S[t] = np.linalg.lstsq(feats(d[NAMES].values), d[col].values, rcond=None)[0]
    return S

def predict(S, X): return {t: feats(X)@b for t, b in S.items()}

def direct(x, T4_limit_K):
    o = plant(*x, T4_max=T4_limit_K)
    return o

def direct_row(x, T4_limit_K):
    o = direct(x, T4_limit_K)
    return dict(zip(NAMES, x), eta=o['eta_cc'], Wnet=o['Wnet']/1e3, feasible=o['feasible'],
                **{'m_'+k: v for k, v in o['margins'].items()}), o

# ---------- pymoo problems ----------
class SO(Problem):
    def __init__(s, S, shift):
        super().__init__(n_var=5, n_obj=1, n_ieq_constr=len(MARG), xl=LO, xu=HI); s.S, s.shift = S, shift
    def _evaluate(s, X, out, *a, **k):
        P = predict(s.S, X); P['T4'] = P['T4']+s.shift
        out['F'] = -P['eta']; out['G'] = -np.column_stack([P[m]-BUF[m] for m in MARG])

class BO(Problem):
    def __init__(s, S, shift):
        super().__init__(n_var=5, n_obj=2, n_ieq_constr=len(MARG), xl=LO, xu=HI); s.S, s.shift = S, shift
    def _evaluate(s, X, out, *a, **k):
        P = predict(s.S, X); P['T4'] = P['T4']+s.shift
        out['F'] = np.column_stack([-P['eta'], -P['Wnet']]); out['G'] = -np.column_stack([P[m]-BUF[m] for m in MARG])

def run_ga(S, shift, seed=SEED):
    r = minimize(SO(S, shift), GA(pop_size=100), ('n_gen', 200), seed=seed, verbose=False)
    return r.X, -r.F[0]

from scipy.optimize import differential_evolution
SC = dict(T4=10, stack=10, pinch=10, quality=0.02, approach=10, phi=0.05, superheat=10)
def reference_optimum(T4K, seed=SEED):
    """Ground truth: global search directly on the physics model (slow; used only to quantify the surrogate's gap)."""
    def f(x):
        o = plant(*x, T4_max=T4K)
        if not np.isfinite(o['eta_cc']): return 10.
        pen = sum(max(0., -o['margins'][m])/SC[m] for m in MARG)
        return -o['eta_cc']+5*pen
    r = differential_evolution(f, list(zip(LO, HI)), popsize=20, maxiter=120, seed=seed, tol=1e-9, polish=False)
    o = plant(*r.x, T4_max=T4K); return r.x, o

def active(margins):
    return [m for m in MARG if margins[m] < ACTIVE_TOL[m]]

# ---------- full pipeline for one HRSG-inlet limit ----------
def pipeline(df0, limit_C, max_ref=6, log=True):
    T4K = limit_C+273.15; shift = T4K-T4_BASE_K          # surrogate m_T4 was built for 650 C -> shift it
    df = df0.copy(); rng_i = 0
    for it in range(max_ref+1):
        S = fit(df); x, eta_s = run_ga(S, shift, seed=SEED+it)
        row, o = direct_row(x, T4K); gap = eta_s-(row['eta'] if np.isfinite(row['eta']) else 0)
        if log: print(f"  [{limit_C} C] iter {it}: surrogate eta={100*eta_s:.2f}%  direct eta={100*row['eta']:.2f}%  gap={100*gap:+.3f} pp  direct feasible={row['feasible']}")
        if abs(gap) <= 0.002 and row['feasible']: break
        # adaptive refinement: 60 LHS points in a trust region (+-8 % of range) around x*, evaluated with the direct model
        lo = np.maximum(LO, x-0.08*(HI-LO)); hi = np.minimum(HI, x+0.08*(HI-LO))
        pts = qmc.scale(qmc.LatinHypercube(d=5, seed=SEED+100+it).random(60), lo, hi)
        new = pd.DataFrame([direct_row(p, T4K)[0] for p in pts])
        df = pd.concat([df, new[df.columns.intersection(new.columns)]], ignore_index=True)
    marg = o['margins']
    return dict(limit_C=limit_C, x=x, eta_s=eta_s, eta=row['eta'], Wnet_MW=row['Wnet'], feasible=row['feasible'], gap_pp=100*gap,
                iters=it, active=active(marg), margins=marg, out=o, df=df, S=S, shift=shift)

if __name__ == "__main__":
    df0 = pd.read_csv('test_designs_500.csv')[NAMES+['eta', 'Wnet', 'feasible']+['m_'+m for m in MARG]+['m_TIT']]
    print("=== Single-objective GA + verification + refinement ===")
    LIMS = (500, 550, 600, 650, 700)
    res = {c: pipeline(df0, c) for c in LIMS}
    for c in LIMS:
        xr, orr = reference_optimum(c+273.15); res[c]['ref'] = (xr, orr); print(f'  [{c} C] direct-model reference optimum: eta={100*orr["eta_cc"]:.2f}%  feasible={orr["feasible"]}')

    rows = []
    for c, r in res.items():
        o = r['out']; g = o['gt']
        rows.append(dict(HRSG_limit_C=c, rp=r['x'][0], TIT_K=r['x'][1], Ps_bar=r['x'][2], Ts_K=r['x'][3], Pcond_bar=r['x'][4],
                         eta_surrogate_pct=100*r['eta_s'], eta_direct_pct=100*r['eta'], gap_pp=r['gap_pp'], Wnet_MW=r['Wnet_MW'],
                         spec_work_kJperkg=o['w_spec'], work_ratio_ST_GT=o['work_ratio'], HRSG_eff=o['eps_hrsg'], T4_C=o['T4']-273.15,
                         Tstack_C=o['Tstack']-273.15, x_exit=o['rk']['x6'], phi=g['phi'], feasible=r['feasible'],
                         refinements=r['iters'], active=' + '.join(r['active']), eta_reference_pct=100*r['ref'][1]['eta_cc'], surrogate_vs_reference_pp=100*(r['eta']-r['ref'][1]['eta_cc']),
                         ref_rp=r['ref'][0][0], ref_TIT=r['ref'][0][1], ref_Ps=r['ref'][0][2], ref_Ts=r['ref'][0][3], ref_Pcond=r['ref'][0][4]))
    tab = pd.DataFrame(rows); tab.to_csv('best_design_summary.csv', index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
    print("\n", tab.round(3).T.to_string(header=False))

    # ---------- bi-objective (650 C case, refined surrogate) ----------
    print("\n=== Bi-objective NSGA-II (eta_cc vs Wnet) ===")
    b = res[650]; T4K = 650+273.15
    rb = minimize(BO(b['S'], 0.0), NSGA2(pop_size=100), ('n_gen', 200), seed=SEED, verbose=False)
    Xp = rb.X; ver = [direct_row(x, T4K)[0] for x in Xp]; V = pd.DataFrame(ver)
    V['eta_s'] = -rb.F[:, 0]; V['Wnet_s'] = -rb.F[:, 1]
    ok = V[V.feasible].copy()
    # non-dominated filter on DIRECT values
    keep = [i for i, a in ok.iterrows() if not ((ok.eta >= a.eta) & (ok.Wnet >= a.Wnet) & ((ok.eta > a.eta) | (ok.Wnet > a.Wnet))).any()]
    pf = ok.loc[keep].sort_values('Wnet'); pf.to_csv('best_tradeoff_designs_first.csv', index=False); V.to_csv('all_tradeoff_designs_checked.csv', index=False)
    print(f"surrogate front: {len(V)} designs; direct-verified feasible: {len(ok)}; direct non-dominated: {len(pf)}")
    print(f"  eta range {100*pf.eta.min():.2f}-{100*pf.eta.max():.2f} %   Wnet range {pf.Wnet.min():.1f}-{pf.Wnet.max():.1f} MW")
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    ax.scatter(V.Wnet_s, 100*V.eta_s, s=10, c='lightgray', label='NSGA-II front (surrogate)')
    ax.plot(pf.Wnet, 100*pf.eta, 'o-', ms=4, c='tab:blue', label='verified with direct model')
    ax.scatter([b['Wnet_MW']], [100*b['eta']], marker='*', s=260, c='red', zorder=5, label='single-objective optimum (surrogate-GA, verified)')
    ro = b['ref'][1]; ax.scatter([ro['Wnet']/1e3], [100*ro['eta_cc']], marker='D', s=60, c='green', zorder=5, label='direct-model reference optimum')
    ax.set_xlabel('Net power $\\dot W_{net}$ (MW)  [100 kg/s air]'); ax.set_ylabel('$\\eta_{cc}$ (%)'); ax.grid(alpha=.3); ax.legend(fontsize=8)
    ax.set_title('Pareto front: efficiency vs net power (HRSG inlet <= 650 C)'); fig.tight_layout(); fig.savefig('best_tradeoff_curve_first.png', dpi=150)
    print(pf[NAMES+['eta', 'Wnet']].round(4).iloc[[0, len(pf)//4, len(pf)//2, 3*len(pf)//4, -1]].to_string())
