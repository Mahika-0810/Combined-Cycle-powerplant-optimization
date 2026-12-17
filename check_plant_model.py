"""Automatic validation (Checks 1-3 of the project brief).
Run:  python -m pytest -s check_plant_model.py      (asserts tolerances)
  or: python check_plant_model.py                  (also writes model_check_results.csv for the report)"""
import numpy as np, pandas as pd
from plant_model import Gas, rankine, plant, hrsg_solve, air_gas, LHV

# OFFICIAL acceptance tolerances from the project brief (Sec. 1.7): 0.5 % gas side, 0.1 % steam side. No row is relaxed.
# Checks 4-6 are ADDITIONAL diagnostic comparisons (textbook examples), not part of the official acceptance criteria.
TOL_GAS, TOL_STEAM = 0.5, 0.1       # percent
TOL_DIAG = 0.5                      # percent, textbook-example diagnostics (Checks 4-5)
pct = lambda a, b: 100*abs(a-b)/abs(b)

def check1_rows():
    # Same air model as the plant (21 % O2 / 79 % N2 by mole, species Table A.6 polynomials). The single-species 'AIR' row of A.6
    # gave 0.68 % (Pr3), 0.88 % (wnet), 0.58 % (qh) errors vs Tables A.7; the O2/N2 mixture used by the plant meets 0.5 % on every row.
    air = air_gas(); off = 300.47-air.h(300.)                     # anchor enthalpy to Table A.7.1 at 300 K
    H = lambda T: air.h(T)+off; PR = lambda T: 1.1146*np.exp((air.so(T)-air.so(300.))/air.R)
    T2s = air.T_isentropic(300., 15); h1 = 300.47; h2 = h1+(H(T2s)-h1)/.86; T2 = air.T_from_h(h2-off)
    h3 = H(1400.); T4s = air.T_isentropic(1400., 1/15); h4 = h3-.89*(h3-H(T4s)); T4 = air.T_from_h(h4-off)
    wc, wt, qh = h2-h1, h3-h4, h3-h2
    return [('1', 'T2s (K)', 641.2, T2s), ('1', 'h2s', 650.81, H(T2s)), ('1', 'Pr2s', 16.72, PR(T2s)), ('1', 'T2 (K)', 694.7, T2),
            ('1', 'h2', 707.87, h2), ('1', 'h3', 1515.27, h3), ('1', 'Pr3', 361.62, PR(1400.)), ('1', 'T4s (K)', 707.3, T4s),
            ('1', 'h4s', 721.47, H(T4s)), ('1', 'T4 (K)', 787.7, T4), ('1', 'h4', 808.77, h4), ('1', 'wc', 407.4, wc),
            ('1', 'wt', 706.5, wt), ('1', 'wnet', 299.1, wt-wc), ('1', 'qh', 807.4, qh), ('1', 'eta_th (%)', 37.05, 100*(wt-wc)/qh)]

def check2_rows():
    r = rankine(30, 723.15, .075)
    return [('2', n, hv, r[k] if k != 'eta%' else 100*r['eta']) for n, k, hv in
            [('h5', 'h5', 3344.0), ('s5', 's5', 7.0833), ('h6s', 'h6s', 2208.4), ('h6', 'h6', 2378.8), ('h7', 'h7', 168.77),
             ('s7', 's7', .5763), ('h8', 'h8', 172.54), ('x6s', 'x6s', .848), ('x6', 'x6', .919), ('wst', 'wst', 965.2),
             ('wp', 'wp', 3.77), ('wnet', 'wnet', 961.4), ('qH', 'qH', 3171.5), ('eta%', 'eta%', 30.3)]]


def check4_rows():
    """Published textbook example: Borgnakke & Sonntag Problem 12.110 (steam bottoming cycle on 175 kg/s of 600 C turbine exhaust,
    3 MPa / 500 C / 10 kPa, ideal turbine & pump, counterflow HRSG with 20 K pinch). Textbook uses constant cp = 1.004 kJ/kg-K for air.
    Hand values below are computed from table data (B.1.2/B.1.3) so they can be traced without software."""
    Tsat, hf, h5 = 233.90, 1008.42, 3456.5                     # 3 MPa: Tsat (C), hf, h(500 C)  [Tables B.1.2, B.1.3]
    h8 = 191.83+0.00101*(3000-10)                              # ideal pump, 10 kPa -> 3 MPa
    cp, ma, Tp = 1.004, 175.0, Tsat+20.
    mw = ma*cp*(600-Tp)/(h5-hf); Tout = Tp-mw*(hf-h8)/(ma*cp)
    g = Gas({'AIR': 1.0}); g.c = np.array([cp, 0, 0, 0])      # constant-cp air, as in the textbook solution
    r = rankine(30, 773.15, .1, est=1.0, ep=1.0); ms, Ts = hrsg_solve(g, ma, 873.15, r, 20.)
    return [('4', 'Prob 12.110: max water flow (kg/s)', mw, ms), ('4', 'Prob 12.110: air exit T (C)', Tout, Ts-273.15)]

def check5_rows():
    """Borgnakke & Sonntag Problem 12.114: FULL combined cycle (Fig. 12.21). Air 100 kPa/25 C, rp=14, QH=60 MW, T3=1250 C,
    exhaust 100 kPa, HRSG gas exit 200 C; steam: sat. liquid 10 kPa, pump exit 12.5 MPa, turbine inlet 500 C; all reversible.
    Hand value = closed-form cold-air solution (k = 1.4, cp = 1.004); code = Gas/isentropic/HRSG/Rankine routines with constant cp."""
    cp, k, T1, T3, P, QH = 1.004, 1.4, 298.15, 1523.15, 14., 60000.
    r = rankine(125, 773.15, .1, est=1.0, ep=1.0)
    T2 = T1*P**((k-1)/k); T4 = T3/P**((k-1)/k)                          # closed-form isentropic relations
    m = QH/(cp*(T3-T2)); wgt = m*cp*((T3-T4)-(T2-T1)); qh = m*cp*(T4-473.15); ms = qh/r['qH']; wst = ms*r['wnet']
    hand = [m, ms, wgt/1e3, wst/1e3, 100*(wgt+wst)/QH]
    g = Gas({'AIR': 1.0}); g.c = np.array([cp, 0, 0, 0])
    T2c, T4c = g.T_isentropic(T1, P), g.T_isentropic(T3, 1/P)
    mc = QH/(g.h(T3)-g.h(T2c)); wc = mc*((g.h(T3)-g.h(T4c))-(g.h(T2c)-g.h(T1)))
    qc = mc*(g.h(T4c)-g.h(473.15)); msc = qc/r['qH']; wsc = msc*r['wnet']
    code = [mc, msc, wc/1e3, wsc/1e3, 100*(wc+wsc)/QH]
    names = ['air flow (kg/s)', 'steam flow (kg/s)', 'GT net power (MW)', 'ST net power (MW)', 'overall efficiency (%)']
    return [('5', 'Prob 12.114: '+n, h, c) for n, h, c in zip(names, hand, code)]

def check6_rows():
    """Same Problem 12.114, compared with the PRINTED textbook answer (58.3 kg/s, 6.259 kg/s, 0.634) using the full variable-cp model."""
    g = Gas({'AIR': 1.0}); T1, T3, P, QH = 298.15, 1523.15, 14., 60000.
    T2, T4 = g.T_isentropic(T1, P), g.T_isentropic(T3, 1/P)
    m = QH/(g.h(T3)-g.h(T2)); wgt = m*((g.h(T3)-g.h(T4))-(g.h(T2)-g.h(T1))); qh = m*(g.h(T4)-g.h(473.15))
    r = rankine(125, 773.15, .1, est=1.0, ep=1.0); ms = qh/r['qH']; wst = ms*r['wnet']
    return [('6', 'Prob 12.114 book answer: air flow (kg/s), variable cp', 58.3, m), ('6', 'Prob 12.114 book answer: steam flow (kg/s), variable cp', 6.259, ms),
            ('6', 'Prob 12.114 book answer: overall efficiency, variable cp', 0.634, (wgt+wst)/QH)]

def tol(check, name):
    if check == '6': return 0.5 if 'efficiency' in name else 2.0     # book uses Table A.7 air; code uses A.6 polynomial (rated to ~1200 K, T3 = 1523 K)
    if check == '1': return TOL_GAS
    return TOL_DIAG if check in ('4', '5') else TOL_STEAM

def independent_balance(args):
    """Check 3 (independent): rebuild every term of  m_f*LHV*eta_comb = W_GT + W_ST + Q_stack + Q_cond  from STATE TEMPERATURES,
    not from the Q dict that plant() returns.  Gas side: compressor work from air.h(T2), turbine work from products h(TIT)-h(T4),
    stack loss from h(T_stack) of the product mixture.  Steam side: ms re-derived from the GAS-side HRSG heat release
    ms = mg*(h(T4)-h(Tstack))/(h5-h8); condenser heat from ms*(h6-h7).  The residual is the combustor loss (2 %) bookkeeping + solver tolerance."""
    o = plant(*args); g = o['gt']; pg = g['prod']; r = o['rk']; air = air_gas()
    mair = 100.0; mg = mair*(1+g['f']); mf = mair*g['f']
    W_GT = mg*(pg.h(args[1])-pg.h(g['T4'])) - mair*air.h(g['T2'])           # turbine - compressor, kW
    ms = mg*(pg.h(g['T4'])-pg.h(o['Tstack']))/(r['h5']-r['h8'])             # steam flow from gas-side heat release
    W_ST = ms*((r['h5']-r['h6'])-(r['h8']-r['h7']))
    Q_cond = ms*(r['h6']-r['h7']); Q_stack = mg*pg.h(o['Tstack'])
    fuel = mf*LHV*0.98
    return fuel, W_GT+W_ST+Q_stack+Q_cond, ms/o['ms']

def check3_rows():
    out = []
    for i, a in enumerate([(15, 1400, 30, 723.15, .075), (10, 1300, 20, 650, .1), (25, 1450, 50, 700, .06)]):
        fuel, rhs, ratio = independent_balance(a)
        out.append(('3', f'energy balance case {i+1}: |fuel*eta_comb-(W+stack+cond)|/fuel', 0.0, abs(fuel-rhs)/fuel))
        out.append(('3', f'steam-flow consistency case {i+1}: ms(gas side)/ms(code) - 1', 0.0, abs(ratio-1)))
    return out

def table():
    rows = []
    for c, n, hv, cv in check1_rows()+check2_rows()+check4_rows()+check5_rows()+check6_rows():
        rows.append(dict(Check=c, Quantity=n, Hand_value=hv, Code_output=cv, Pct_diff=pct(cv, hv), Tol_pct=tol(c, n), Result='PASS' if pct(cv, hv) < tol(c, n) else 'FAIL'))
    for c, n, hv, cv in check3_rows():
        rows.append(dict(Check=c, Quantity=n, Hand_value=hv, Code_output=cv, Pct_diff=100*cv, Tol_pct=1e-3, Result='PASS' if cv < 1e-5 else 'FAIL'))
    return pd.DataFrame(rows)

def test_check1_gas_turbine():
    t = table(); bad = t[(t.Check == '1') & (t.Result == 'FAIL')]; assert bad.empty, bad
def test_check2_rankine():
    t = table(); bad = t[(t.Check == '2') & (t.Result == 'FAIL')]; assert bad.empty, bad
    assert rankine(30, 723.15, .075)['x6'] >= .88            # constraint C5
def test_check4_textbook_hrsg_example():
    t = table(); bad = t[(t.Check == '4') & (t.Result == 'FAIL')]; assert bad.empty, bad

def test_check5_textbook_combined_cycle():
    t = table(); bad = t[(t.Check == '5') & (t.Result == 'FAIL')]; assert bad.empty, bad

def test_check6_book_answer():
    t = table(); bad = t[(t.Check == '6') & (t.Result == 'FAIL')]; assert bad.empty, bad

def test_check3_energy_balance():
    t = table(); bad = t[(t.Check == '3') & (t.Result == 'FAIL')]; assert bad.empty, bad

if __name__ == '__main__':
    t = table(); t.to_csv('model_check_results.csv', index=False)
    pd.set_option('display.width', 200); print(t.round(4).to_string(index=False))
    print('\nOVERALL:', 'ALL PASS' if (t.Result == 'PASS').all() else 'SOME FAIL')
