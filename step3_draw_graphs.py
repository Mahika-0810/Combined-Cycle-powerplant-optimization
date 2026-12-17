"""Part D: report plots.  Needs plant_model.py.  Run: python step3_draw_graphs.py
Outputs: gas_turbine_efficiency_vs_pressure.png, diagram_starting_design.png, diagram_best_design.png"""
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 11})     # larger text so the wide 3-panel figures stay legible when placed on a slide
from CoolProp.CoolProp import PropsSI as PS
from plant_model import plant, gt_cycle, air_gas, TREF

# ---------- 1. gas turbine alone: eta vs rp at fixed TIT (the familiar maximum) ----------
rps = np.linspace(4, 45, 83)
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for TIT in (1200, 1300, 1400, 1500):
    e = np.array([gt_cycle(r, TIT)['eta_gt'] for r in rps])*100; w = np.array([gt_cycle(r, TIT)['wnet'] for r in rps])
    l, = ax[0].plot(rps, e, label=f'TIT = {TIT} K'); ax[0].plot(rps[e.argmax()], e.max(), 'o', c=l.get_color())
    ax[1].plot(rps, w, c=l.get_color()); ax[1].plot(rps[w.argmax()], w.max(), 'o', c=l.get_color())
ax[0].set(xlabel='pressure ratio $r_p$', ylabel='gas-turbine efficiency (%)', title='Efficiency peaks at higher $r_p$ as TIT rises'); ax[0].legend(); ax[0].grid(alpha=.3)
ax[1].set(xlabel='pressure ratio $r_p$', ylabel='net specific work (kJ/kg air)', title='Specific work peaks earlier (dots = maxima)'); ax[1].grid(alpha=.3)
fig.tight_layout(); fig.savefig('gas_turbine_efficiency_vs_pressure.png', dpi=150); plt.close(fig)

# ---------- 2. T-s (gas, steam) and T-Q (HRSG) diagrams ----------
def diagrams(args, title, fname):
    o = plant(*args); g = o['gt']; r = o['rk']; pg = g['prod']; air = air_gas(); rp, TIT, Ps, Ts, Pc = args
    P1, P3, P4 = 101.3, g['P3'], 105.0
    sa = lambda T, P: air.so(T)-air.so(TREF)-air.R*np.log(P/P1)      # kJ/kg-K, relative
    sp = lambda T, P: pg.so(T)-pg.so(TREF)-pg.R*np.log(P/P1)
    T1 = TREF; fig, ax = plt.subplots(1, 3, figsize=(13, 4.8))
    # gas T-s
    a = ax[0]; Tr = np.linspace(T1, g['T2'], 40)
    s1, s2, s3, s4 = sa(T1, P1), sa(g['T2'], P3), sp(TIT, P3), sp(g['T4'], P4)
    a.plot([s1, s2], [T1, g['T2']], 'b-', lw=2); a.plot([s1, sa(g['T2s'], P3)], [T1, g['T2s']], 'b:', lw=1)
    Tc = np.linspace(g['T2'], TIT, 40); a.plot(sp(Tc, P3)-(sp(g['T2'], P3)-s2), Tc, 'r-', lw=2)     # combustion isobar (offset to join compressor exit)
    s3p = sp(TIT, P3)-(sp(g['T2'], P3)-s2); s4p = s3p+(s4-s3)
    a.plot([s3p, s4p], [TIT, g['T4']], 'g-', lw=2); a.plot([s3p, s3p+(sp(g['T4s'], P4)-s3)], [TIT, g['T4s']], 'g:', lw=1)
    Te = np.linspace(g['T4'], o['Tstack'], 30); a.plot(sp(Te, P4)-(sp(g['T4'], P4)-s4p), Te, 'm-', lw=2)
    for n, (s, T) in {'1': (s1, T1), '2': (s2, g['T2']), '3': (s3p, TIT), '4': (s4p, g['T4'])}.items(): a.annotate(n, (s, T), textcoords='offset points', xytext=(5, 4), weight='bold')
    a.set(xlabel='s (kJ/kg·K, relative)', ylabel='T (K)', title='Gas side T–s (1-2 comp, 2-3 comb, 3-4 turb, 4→stack HRSG)'); a.grid(alpha=.3)
    # steam T-s
    a = ax[1]; Ps_, Pc_ = Ps*1e5, Pc*1e5
    Tc_ = np.linspace(280, 640, 200); sl = [PS('S', 'T', T, 'Q', 0, 'Water')/1e3 for T in Tc_]; sv = [PS('S', 'T', T, 'Q', 1, 'Water')/1e3 for T in Tc_]
    a.plot(sl, Tc_, 'k-', lw=1); a.plot(sv, Tc_, 'k-', lw=1)
    h = lambda P, hh: PS('S', 'P', P, 'H', hh*1e3, 'Water')/1e3; T_ = lambda P, hh: PS('T', 'P', P, 'H', hh*1e3, 'Water')
    hs = np.linspace(r['h8'], r['h5'], 80); a.plot([h(Ps_, x) for x in hs], [T_(Ps_, x) for x in hs], 'r-', lw=2)               # 8->5 heating
    s5 = r['s5']; s6 = PS('S', 'P', Pc_, 'H', r['h6']*1e3, 'Water')/1e3; T6 = PS('T', 'P', Pc_, 'H', r['h6']*1e3, 'Water')
    a.plot([s5, s6], [Ts, T6], 'g-', lw=2); a.plot([s5, s5], [Ts, PS('T', 'P', Pc_, 'S', s5*1e3, 'Water')], 'g:', lw=1)
    s7 = r['s7']; s8 = PS('S', 'P', Ps_, 'H', r['h8']*1e3, 'Water')/1e3
    a.plot([s6, s7], [T6, T6], 'b-', lw=2); a.plot([s7, s8], [T6, r['T8']], 'b-', lw=2)
    for n, (s, T) in {'5': (s5, Ts), '6': (s6, T6), '7': (s7, T6), '8': (s8, r['T8'])}.items(): a.annotate(n, (s, T), textcoords='offset points', xytext=(5, 4), weight='bold')
    a.set(xlabel='s (kJ/kg·K)', ylabel='T (K)', title='Steam side T–s (5-6 turbine, 6-7 cond, 7-8 pump, 8-5 HRSG)'); a.grid(alpha=.3); a.set_xlim(0, 10)
    # T-Q
    a = ax[2]; ms = o['ms']; mg = 100*(1+g['f'])
    Qe, Qv, Qs = ms*(r['hf']-r['h8']), ms*(r['hg']-r['hf']), ms*(r['h5']-r['hg'])
    Qc = np.array([0, Qe, Qe+Qv, Qe+Qv+Qs])/1e3
    qs = np.linspace(0, Qe, 25); cold_e = [PS('T', 'P', Ps_, 'H', (r['h8']+q/ms)*1e3, 'Water') for q in qs]
    qh = np.linspace(Qe+Qv, Qe+Qv+Qs, 25); cold_s = [PS('T', 'P', Ps_, 'H', (r['hg']+(q-Qe-Qv)/ms)*1e3, 'Water') if (q-Qe-Qv) > 0 else r['Tsat'] for q in qh]
    a.plot(qs/1e3, cold_e, 'b-', lw=2, label='water/steam'); a.plot([Qe/1e3, (Qe+Qv)/1e3], [r['Tsat']]*2, 'b-', lw=2); a.plot(qh/1e3, cold_s, 'b-', lw=2)
    qg = np.linspace(0, Qc[-1]*1e3, 40); hg0 = pg.h(o['Tstack']); Tg = [pg.T_from_h(hg0+q/mg) for q in qg]
    a.plot(qg/1e3, np.array(Tg), 'r-', lw=2, label='exhaust gas')
    a.annotate(f"pinch ΔT = {o['Tp']-r['Tsat']:.0f} K", (Qe/1e3, r['Tsat']), textcoords='offset points', xytext=(10, -28), color='purple', arrowprops=dict(arrowstyle='->', color='purple'))
    a.set(xlabel='heat transferred Q (MW)', ylabel='T (K)', title='HRSG T–Q (economizer | evaporator | superheater)'); a.grid(alpha=.3); a.legend()
    for q in Qc[1:3]: a.axvline(q, c='gray', ls=':', lw=1)
    fig.suptitle(f"{title}:  rp={rp:.1f}, TIT={TIT:.0f} K, Ps={Ps:.1f} bar, Ts={Ts:.0f} K, Pcond={Pc:.3f} bar   →   η_cc={100*o['eta_cc']:.2f}%, Wnet={o['Wnet']/1e3:.1f} MW", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, .94]); fig.savefig(fname, dpi=140); plt.close(fig)

diagrams((15, 1400, 30, 723.15, 0.075), 'BASELINE', 'diagram_starting_design.png')
try:
    import pandas as pd; t = pd.read_csv('best_design_summary.csv').set_index('HRSG_limit_C').loc[650]
    opt = (t.rp, t.TIT_K, t.Ps_bar, t.Ts_K, t.Pcond_bar)
except Exception: opt = (19.582, 1500, 54.841, 814.144, 0.05)
diagrams(opt, 'OPTIMUM (650 °C HRSG limit)', 'diagram_best_design.png')
print('saved gas_turbine_efficiency_vs_pressure.png, diagram_starting_design.png, diagram_best_design.png')
