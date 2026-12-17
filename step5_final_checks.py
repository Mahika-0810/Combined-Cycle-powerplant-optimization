"""Part F: evidence for the report/viva (post-processing only; the optimisation results are NOT changed).
 (1) numerical constraint margins at every candidate optimum, separating ACTIVE CONSTRAINTS from VARIABLES AT THEIR BOUNDS
 (2) independent HRSG temperature profile (all three sections) + T-Q plots, and a design-space sweep showing no temperature cross
 (3) direct-model reference candidate (differential evolution) vs refined GA candidate: feasibility and margins
 (4) surrogate failure near constraint boundaries (false-feasible / false-infeasible counts on the held-out 20 %)
 (5) quantitative Pareto recommendation: knee point vs max-efficiency vs max-power
Needs: plant_model.py, step2_find_best_design.py, and the CSVs from partB/C/E.   Run: python step5_final_checks.py
Outputs: safety_limits_best_design.csv, heat_recovery_temperatures.csv, heat_recovery_temperature_plot.png, heat_recovery_design_sweep.csv,
         shortcut_errors_near_limits.csv, final_design_recommendation.csv, summary_final_checks.txt"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from plant_model import plant, hrsg_profile
from step2_find_best_design import NAMES, LO, HI, MARG, ACTIVE_TOL, fit, predict

T4K = 650 + 273.15
UNIT = dict(TIT='K', T4='K', approach='K', superheat='K', quality='-', phi='-', pinch='K', stack='K')
ALLM = ['TIT'] + MARG
out_txt = []
def say(s=''): print(s, flush=True); out_txt.append(s)

# ---------------- candidate designs ----------------
summ = pd.read_csv('best_design_summary.csv'); s650 = summ[summ.HRSG_limit_C == 650].iloc[0]
pf = pd.read_csv('best_tradeoff_designs_final.csv'); G = pd.read_csv('repeat_runs_check.csv'); gbest = G[G.feasible].sort_values('eta_direct_pct').iloc[-1]
e = (pf.eta - pf.eta.min()) / (pf.eta.max() - pf.eta.min()); w = (pf.Wnet - pf.Wnet.min()) / (pf.Wnet.max() - pf.Wnet.min())
knee = pf.iloc[int(np.argmax(((e + w - 1) / np.sqrt(2)).values))]            # same definition as step4_find_best_tradeoffs.py
D = {'single-objective GA (650 C, first run)': [s650.rp, s650.TIT_K, s650.Ps_bar, s650.Ts_K, s650.Pcond_bar],
     'GA best of 8 seeds (refined surrogate)': [gbest[n] for n in NAMES],
     'direct-model reference (DE + penalty)': [s650.ref_rp, s650.ref_TIT, s650.ref_Ps, s650.ref_Ts, s650.ref_Pcond],
     'Pareto max-efficiency': [pf.loc[pf.eta.idxmax(), n] for n in NAMES],
     'Pareto knee point': [knee[n] for n in NAMES],
     'Pareto max-power': [pf.loc[pf.Wnet.idxmax(), n] for n in NAMES]}
R = {k: plant(*x, T4_max=T4K) for k, x in D.items()}

# ---------------- (1) margins & activity ----------------
rows = []
say('=== (1) Constraint margins at candidate designs (margin >= 0 feasible; ACTIVE if margin < tolerance) ===')
for k, o in R.items():
    say(f"\n{k}: eta = {100*o['eta_cc']:.3f} %  Wnet = {o['Wnet']/1e3:.2f} MW  feasible = {o['feasible']}")
    for m in ALLM:
        v = o['margins'][m]; tol = ACTIVE_TOL.get(m, 5)
        st = 'VIOLATED' if v < 0 else ('ACTIVE' if v < tol else 'slack')
        rows.append(dict(design=k, constraint=m, margin=v, unit=UNIT[m], status=st)); say(f"   {m:10s} margin = {v:10.4f} {UNIT[m]:2s}  {st}")
    x = D[k]; atb = [f"{n}={'upper' if (v-l)/(h-l) > .99 else 'lower'}" for n, v, l, h in zip(NAMES, x, LO, HI) if (v-l)/(h-l) > .99 or (v-l)/(h-l) < .01]
    say(f"   variables at design-space bounds (NOT physical constraints): {atb or 'none'}")
    say("   evaporator pinch (10 K) is imposed by construction in hrsg_solve -> always active, listed separately from the 'pinch' (economizer cold-end) margin")
pd.DataFrame(rows).to_csv('safety_limits_best_design.csv', index=False)

# ---------------- (2) HRSG profile ----------------
say('\n=== (2) Independent HRSG profile (gas/steam temperatures at all three sections) ===')
prow = []; fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
for k, o in R.items():
    if not o['feasible']: say(f'{k}: infeasible, no profile'); continue
    P = hrsg_profile(o)
    for s in P['sections']: prow.append(dict(design=k, **{a: (b - 273.15 if a.startswith(('gas', 'steam')) else b) for a, b in s.items() if a != 'section'}, section=s['section'],
                                           min_dT_K=P['min_dT_K'], ok=P['ok']))
    say(f"{k}: ok={P['ok']}  min dT over all section ends = {P['min_dT_K']:.2f} K  evaporator-exit recompute residual = {P['evap_resid_K']:.2e} K  flags={P['flags']}")
    for ax, key in zip(axs, ['single-objective GA (650 C, first run)', 'Pareto knee point']):
        if k == key:
            Q = P['Q_cum_MW']; ax.plot(Q, np.array(P['Tgas']) [::-1] - 273.15, 'r-o', label='flue gas'); ax.plot(Q, np.array(P['Tsteam'])[::-1] - 273.15, 'b-o', label='water/steam')
            ax.set_title(f"{key}\nmin dT = {P['min_dT_K']:.1f} K (evap. pinch 10 K, SH approach >= 5 K)", fontsize=9); ax.set_xlabel('cumulative heat Q (MW) from cold end'); ax.set_ylabel('T (C)'); ax.grid(alpha=.3); ax.legend()
fig.tight_layout(); fig.savefig('heat_recovery_temperature_plot.png', dpi=150)
pd.DataFrame(prow).to_csv('heat_recovery_temperatures.csv', index=False)

# design-space sweep: every feasible DOE point (+ refined Pareto designs) -> any temperature cross / pinch violation?
doe = pd.read_csv('test_designs_500.csv'); pts = [r[NAMES].values.astype(float) for _, r in doe[doe.feasible].iterrows()] + [r[NAMES].values.astype(float) for _, r in pf.iterrows()]
sw = []
for x in pts:
    o = plant(*x, T4_max=T4K)
    if not o['feasible']: continue
    P = hrsg_profile(o); sw.append(dict(zip(NAMES, x), min_dT_K=P['min_dT_K'], ok=P['ok'], **P['flags'], evap_resid_K=P['evap_resid_K'], dT_sh_hot=P['sections'][0]['dT_hot'], dT_eco_cold=P['sections'][2]['dT_cold']))
SW = pd.DataFrame(sw); SW.to_csv('heat_recovery_design_sweep.csv', index=False)
say(f"\nSweep over {len(SW)} plant()-feasible designs: profile OK for {int(SW.ok.sum())}; min dT overall = {SW.min_dT_K.min():.2f} K; min SH hot-end approach = {SW.dT_sh_hot.min():.2f} K; min eco cold-end dT = {SW.dT_eco_cold.min():.2f} K; max |evap residual| = {SW.evap_resid_K.abs().max():.1e} K")
say('Any design with ok == False means the scalar margins were non-negative but the section-by-section profile is NOT physical -> inspect heat_recovery_design_sweep.csv.')

# ---------------- (3) reference vs refined GA ----------------
say('\n=== (3) Direct-model reference candidate (DE + penalty) vs refined GA ===')
ref = R['direct-model reference (DE + penalty)']; ga = R['GA best of 8 seeds (refined surrogate)']
say(f"reference: eta = {100*ref['eta_cc']:.3f} %  feasible = {ref['feasible']}  min margin = {min(ref['margins'].values()):.4f} ({min(ref['margins'], key=ref['margins'].get)})")
say(f"refined GA: eta = {100*ga['eta_cc']:.3f} %  feasible = {ga['feasible']}  min margin = {min(ga['margins'].values()):.4f} ({min(ga['margins'], key=ga['margins'].get)})")
say(f"gap (reference - GA) = {100*(ref['eta_cc']-ga['eta_cc']):+.3f} pp.  If the reference is infeasible (a margin < 0) its efficiency is NOT a valid upper bound: a penalty method can return a slightly infeasible point.")

# ---------------- (4) surrogate near-boundary failure ----------------
say('\n=== (4) Surrogate near constraint boundaries (same 80/20 split as partB: rng(42) permutation) ===')
N = len(doe); idx = np.random.default_rng(42).permutation(N); te = set(idx[:N // 5]); mask = np.array([i in te for i in range(N)])
tr, ts = doe[~mask], doe[mask]; S = fit(tr); Pm = predict(S, ts[NAMES].values); brow = []
for m in ['eta'] + MARG:
    col = m if m == 'eta' else 'm_' + m; ok = ts[col].notna().values; y = ts[col].values[ok]; p = Pm[m][ok]
    if m == 'eta':
        brow.append(dict(target='eta (pp)', rmse=100 * np.sqrt(np.mean((y - p) ** 2)), n=len(y), rmse_near_boundary=np.nan, false_feasible=np.nan, false_infeasible=np.nan)); continue
    band = np.abs(y) < ACTIVE_TOL.get(m, 5) * 3; ff = int(((p >= 0) & (y < 0)).sum()); fi = int(((p < 0) & (y >= 0)).sum())
    brow.append(dict(target='margin ' + m, rmse=np.sqrt(np.mean((y - p) ** 2)), n=len(y), rmse_near_boundary=np.sqrt(np.mean((y[band] - p[band]) ** 2)) if band.any() else np.nan, false_feasible=ff, false_infeasible=fi))
B = pd.DataFrame(brow); B.to_csv('shortcut_errors_near_limits.csv', index=False); say(B.round(4).to_string(index=False))
say('false_feasible = surrogate says margin >= 0 but the direct model says < 0: the failure that makes direct-model verification (and the GA safety buffers BUF) mandatory.')
say('Note: eta RMSE is in percentage points (0.21 pp), i.e. 0.0021 as a fraction -- not 0.21 % relative error.')

# ---------------- (5) Pareto recommendation ----------------
say('\n=== (5) Pareto recommendation: knee vs max-efficiency vs max-power (direct-model values) ===')
mx = R['Pareto max-efficiency']; kn = R['Pareto knee point']; mw = R['Pareto max-power']; rows = []
for k in ['Pareto max-efficiency', 'Pareto knee point', 'Pareto max-power', 'GA best of 8 seeds (refined surrogate)']:
    o = R[k]; rows.append(dict(design=k, eta_pct=100 * o['eta_cc'], Wnet_MW=o['Wnet'] / 1e3, d_eta_vs_maxeta_pp=100 * (o['eta_cc'] - mx['eta_cc']), d_W_vs_maxeta_MW=(o['Wnet'] - mx['Wnet']) / 1e3,
                               d_W_vs_maxeta_pct=100 * (o['Wnet'] / mx['Wnet'] - 1), work_ratio_ST_GT=o['work_ratio'], HRSG_eff=o['eps_hrsg'], rp=D[k][0], Ps_bar=D[k][2], Ts_K=D[k][3]))
PR = pd.DataFrame(rows); PR.to_csv('final_design_recommendation.csv', index=False); say(PR.round(3).to_string(index=False))
dW = (kn['Wnet'] - mx['Wnet']) / 1e3; dE = 100 * (mx['eta_cc'] - kn['eta_cc'])
say(f"\nKnee vs max-efficiency: gives up {dE:.3f} pp of efficiency for {dW:+.2f} MW ({100*(kn['Wnet']/mx['Wnet']-1):+.1f} %) more net power -> {dE/dW if dW else float('nan'):.3f} pp per MW.")
say('The knee point is a TRADE-OFF recommendation (smaller machinery per MW), not the efficiency-maximising design; the max-efficiency design is the Pareto end point listed above.')
open('summary_final_checks.txt', 'w').write('\n'.join(out_txt))
