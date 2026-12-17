"""Part B: LHS design of experiments + quadratic RSM surrogate with ANOVA.
Run:  python step1_try_500_designs.py     (needs plant_model.py in the same folder)
Outputs: test_designs_500.csv, what_affects_efficiency_most.csv, shortcut_model_accuracy.csv, shortcut_vs_real_*.png, shortcut_model_saved.pkl"""
import numpy as np, pandas as pd, pickle
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from statsmodels.stats.anova import anova_lm
from statsmodels.formula.api import ols
from scipy.stats import qmc
from plant_model import plant

SEED, N = 42, 500
NAMES  = ['rp', 'TIT', 'Ps', 'Ts', 'Pcond']
LO = [8, 1200, 10, 500, 0.05];  HI = [30, 1500, 60, 900, 0.15]   # Ts in K, Ps/Pcond in bar

# ---------- Step 1: Latin Hypercube DOE (infeasible points are KEPT and labelled) ----------
X = qmc.scale(qmc.LatinHypercube(d=5, seed=SEED).random(N), LO, HI)
rows = []
for x in X:
    o = plant(*x)
    rows.append(dict(zip(NAMES, x), eta=o['eta_cc'], Wnet=o['Wnet']/1e3,        # Wnet in MW
                     feasible=o['feasible'], **{'m_'+k: v for k, v in o['margins'].items()}))
df = pd.DataFrame(rows)
for c in ['m_stack','m_pinch','m_quality']: df.loc[df[c] < -900, c] = np.nan     # sentinel: no steam cycle exists
df.to_csv('test_designs_500.csv', index=False)
print(f"DOE: {N} points, feasible = {df.feasible.sum()} ({100*df.feasible.mean():.0f}%)")
print("Violated constraints among infeasible points:")
print((df[[c for c in df if c.startswith('m_')]] < 0).sum().to_string())

# ---------- Step 2: quadratic RSM on coded variables (-1..+1) ----------
for n, l, h in zip(NAMES, LO, HI): df['c_'+n] = 2*(df[n]-l)/(h-l)-1
cn = ['c_'+n for n in NAMES]
FORM = '({})**2 + '.format(' + '.join(cn)) + ' + '.join(f'I({c}**2)' for c in cn)
# 80/20 split
rng = np.random.default_rng(SEED); idx = rng.permutation(N); te = set(idx[:N//5])
df['split'] = ['test' if i in te else 'train' for i in range(N)]

targets = ['eta', 'Wnet', 'm_T4', 'm_stack', 'm_pinch', 'm_quality', 'm_approach', 'm_phi', 'm_superheat']
models, metrics = {}, []
for t in targets:
    d = df.dropna(subset=[t]); tr, ts = d[d.split == 'train'], d[d.split == 'test']
    m = ols(f'{t} ~ {FORM}', data=tr).fit(); models[t] = m
    p = m.predict(ts); y = ts[t]
    r2 = 1-((y-p)**2).sum()/((y-y.mean())**2).sum(); rmse = np.sqrt(((y-p)**2).mean())
    metrics.append(dict(target=t, n_train=len(tr), n_test=len(ts), R2_train=m.rsquared, R2_test=r2, RMSE_test=rmse))
    fig, ax = plt.subplots(figsize=(4.5, 4.5)); ax.scatter(y, p, s=14, c=np.where(ts.feasible, 'tab:blue', 'tab:red'))
    lim = [min(y.min(), p.min()), max(y.max(), p.max())]; ax.plot(lim, lim, 'k--', lw=1)
    ax.set_xlabel('direct model'); ax.set_ylabel('RSM prediction'); ax.set_title(f'{t}  R²={r2:.3f}  RMSE={rmse:.4g}\n(red = infeasible)', fontsize=9)
    fig.tight_layout(); fig.savefig(f'shortcut_vs_real_{t}.png', dpi=130); plt.close(fig)
mt = pd.DataFrame(metrics); mt.to_csv('shortcut_model_accuracy.csv', index=False); print("\n", mt.round(4).to_string(index=False))

# ---------- ANOVA for efficiency (which terms matter) ----------
an = anova_lm(models['eta'], typ=2).sort_values('sum_sq', ascending=False)
an['pct_of_SS'] = 100*an['sum_sq']/an['sum_sq'].sum(); an.to_csv('what_affects_efficiency_most.csv')
print("\nTop ANOVA terms for eta:\n", an.head(8)[['sum_sq', 'F', 'PR(>F)', 'pct_of_SS']].round(4).to_string())

# ---------- where does the surrogate fail? error vs closeness to a constraint ----------
d = df[df.split == 'test'].dropna(subset=['eta']).copy(); d['err'] = (models['eta'].predict(d)-d['eta'])*100
d['near_T4'] = d['m_T4'].abs() < 40
print(f"\nTest-set eta error (pp): near HRSG-inlet limit RMSE={np.sqrt((d[d.near_T4].err**2).mean()):.3f}, elsewhere RMSE={np.sqrt((d[~d.near_T4].err**2).mean()):.3f}")
pickle.dump(dict(models=models, LO=LO, HI=HI, NAMES=NAMES), open('shortcut_model_saved.pkl', 'wb'))

def rsm_predict(target, x):
    """x = [rp, TIT, Ps, Ts, Pcond] (real units) -> surrogate prediction (used in Part C)."""
    c = {'c_'+n: 2*(v-l)/(h-l)-1 for n, v, l, h in zip(NAMES, np.atleast_2d(x).T, LO, HI)}
    return models[target].predict(pd.DataFrame({k: np.ravel(v) for k, v in c.items()}))
