"""Part E: (1) adaptive refinement of the bi-objective Pareto front, (2) multi-seed single-objective GA,
(3) knee-point operating choice, (4) active variable-bound report.   Needs plant_model.py, step2_find_best_design.py, test_designs_500.csv.
Run: python step4_find_best_tradeoffs.py     Outputs: best_tradeoff_designs_final.csv, best_tradeoff_curve_final.png, repeat_runs_check.csv, summary_tradeoff_results.txt"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from step2_find_best_design import NAMES, LO, HI, MARG, BO, fit, run_ga, direct_row, SEED

T4K = 650 + 273.15
df = pd.read_csv('test_designs_500.csv')[NAMES + ['eta', 'Wnet', 'feasible'] + ['m_' + m for m in MARG] + ['m_TIT']]
log = []

def nondominated(ok):
    keep = [i for i, a in ok.iterrows() if not ((ok.eta >= a.eta) & (ok.Wnet >= a.Wnet) & ((ok.eta > a.eta) | (ok.Wnet > a.Wnet))).any()]
    return ok.loc[keep].sort_values('Wnet')

# ---------- (1) Pareto refinement: surrogate NSGA-II -> direct verification -> add verified points -> refit ----------
for rnd in range(4):
    S = fit(df)
    rb = minimize(BO(S, 0.0), NSGA2(pop_size=100), ('n_gen', 200), seed=SEED + rnd, verbose=False)
    V = pd.DataFrame([direct_row(x, T4K)[0] for x in rb.X]); V['eta_s'] = -rb.F[:, 0]; V['Wnet_s'] = -rb.F[:, 1]
    ok = V[V.feasible]
    d_eta = 100 * (ok.eta_s - ok.eta).abs(); d_w = (ok.Wnet_s - ok.Wnet).abs()
    log.append(dict(round=rnd, n_front=len(V), n_feasible=len(ok), n_nondominated_direct=len(nondominated(ok)),
                    max_eta_err_pp=d_eta.max(), mean_eta_err_pp=d_eta.mean(), max_Wnet_err_MW=d_w.max(), n_train=len(df)))
    print(log[-1], flush=True)
    df = pd.concat([df, V[df.columns.intersection(V.columns)]], ignore_index=True)   # verified front designs enrich the training set
    if rnd == 3 or (d_eta.max() <= 0.2 and rnd >= 1): final_V = V; break
L = pd.DataFrame(log); L.to_csv('tradeoff_curve_improvement_log.csv', index=False)
ok = final_V[final_V.feasible].copy(); pf = nondominated(ok); pf.to_csv('best_tradeoff_designs_final.csv', index=False)

# ---------- (2) multi-seed single-objective GA on the refined surrogate (650 C) ----------
S = fit(df); rows = []
for sd in range(8):
    x, es = run_ga(S, 0.0, seed=SEED + sd); r, o = direct_row(x, T4K)
    rows.append(dict(seed=SEED + sd, **dict(zip(NAMES, x)), eta_surr_pct=100 * es, eta_direct_pct=100 * r['eta'], gap_pp=100 * (es - r['eta']), Wnet_MW=r['Wnet'], feasible=r['feasible']))
G = pd.DataFrame(rows); G.to_csv('repeat_runs_check.csv', index=False)
best = G[G.feasible].sort_values('eta_direct_pct').iloc[-1]

# ---------- (3) knee point of the verified front (max perpendicular distance to the chord between the end points) ----------
e = (pf.eta - pf.eta.min()) / (pf.eta.max() - pf.eta.min()); w = (pf.Wnet - pf.Wnet.min()) / (pf.Wnet.max() - pf.Wnet.min())
dist = (e + w - 1) / np.sqrt(2)          # chord runs (eta=1,W=0)->(eta=0,W=1); front bulges away from origin
knee = pf.iloc[int(np.argmax(dist.values))]

fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(final_V.Wnet_s, 100 * final_V.eta_s, s=10, c='lightgray', label='NSGA-II front as predicted by (refined) surrogate')
ax.plot(pf.Wnet, 100 * pf.eta, 'o-', ms=4, c='tab:blue', label='direct-model verified, non-dominated')
ax.scatter([best.Wnet_MW], [best.eta_direct_pct], marker='*', s=260, c='red', zorder=5, label='single-objective GA optimum (direct-verified)')
ax.scatter([knee.Wnet], [100 * knee.eta], marker='s', s=90, c='orange', edgecolor='k', zorder=6, label='knee point (suggested operating choice)')
ax.set_xlabel(r'Net power $\dot W_{net}$ (MW) [100 kg/s air]'); ax.set_ylabel(r'$\eta_{cc}$ (%)'); ax.grid(alpha=.3); ax.legend(fontsize=7.5)
ax.set_title('Refined Pareto front: efficiency vs net power (HRSG inlet <= 650 C)'); fig.tight_layout(); fig.savefig('best_tradeoff_curve_final.png', dpi=150)

# ---------- (4) active constraints AND active variable bounds at the optima ----------
summ = pd.read_csv('best_design_summary.csv'); out = []
out.append('Refinement log:\n' + L.round(4).to_string(index=False))
out.append('\nGA multi-seed spread (650 C): eta_direct range %.3f-%.3f %%, std %.4f pp; best feasible: eta=%.3f %%, Wnet=%.1f MW' % (G.eta_direct_pct.min(), G.eta_direct_pct.max(), G.eta_direct_pct.std(), best.eta_direct_pct, best.Wnet_MW))
out.append('\nVerified Pareto front: %d designs, eta %.2f-%.2f %%, Wnet %.1f-%.1f MW' % (len(pf), 100 * pf.eta.min(), 100 * pf.eta.max(), pf.Wnet.min(), pf.Wnet.max()))
out.append('Knee point: ' + ', '.join(f'{n}={knee[n]:.3f}' for n in NAMES) + f', eta={100*knee.eta:.2f} %, Wnet={knee.Wnet:.1f} MW')
out.append('Single-objective dominated by front? ' + str(bool(((pf.eta >= best.eta_direct_pct / 100) & (pf.Wnet >= best.Wnet_MW)).any())))
out.append('\nActive variable bounds at each HRSG-limit optimum (within 1 % of range):')
for _, t in summ.iterrows():
    act = [f'{n}={"upper" if (v - l) / (h - l) > .99 else "lower"}' for n, v, l, h in zip(NAMES, [t.rp, t.TIT_K, t.Ps_bar, t.Ts_K, t.Pcond_bar], LO, HI) if (v - l) / (h - l) > .99 or (v - l) / (h - l) < .01]
    out.append(f'  {int(t.HRSG_limit_C)} C: bounds {act or "none"}; constraints active: {t.active}; eta_direct={t.eta_direct_pct:.2f} %')
open('summary_tradeoff_results.txt', 'w').write('\n'.join(out)); print('\n'.join(out))
