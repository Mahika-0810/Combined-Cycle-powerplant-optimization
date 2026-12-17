"""Direct model (Part A): methane-fired combined cycle (variable-Cp ideal-gas topping + CoolProp Rankine).
Run:  python plant_model.py           (quick self-check + sample plant)
Formal validation (Checks 1-6, tolerances, CSV table) lives in check_plant_model.py.
Note: the 3 kPa HRSG gas-side pressure drop only lowers the stack-gas pressure; for an ideal gas it does not
change any enthalpy used here, so it has no effect on eta_cc (it is not propagated further)."""
import numpy as np
from scipy.optimize import brentq
from CoolProp.CoolProp import PropsSI as PS

RU = 8.314462          # kJ/kmol-K
LHV = 50000.0          # kJ/kg CH4
M = dict(O2=31.999, N2=28.013, CH4=16.043, CO2=44.010, H2O=18.015, AIR=28.97)
# Borgnakke & Sonntag Table A.6: cp[kJ/kgK] = C0 + C1 th + C2 th^2 + C3 th^3, th = T/1000
CP = dict(O2=(0.88, -0.0001, 0.54, -0.33), N2=(1.11, -0.48, 0.96, -0.42),
          CO2=(0.45, 1.67, -1.27, 0.39), H2O=(1.79, 0.107, 0.586, -0.20),
          AIR=(1.05, -0.365, 0.85, -0.39))
TREF = 298.15

class Gas:
    """Mixture defined by mass amounts {species: kg}; properties per kg of mixture."""
    def __init__(self, mass):
        tot = sum(mass.values()); self.y = {k: v/tot for k, v in mass.items()}
        self.c = np.sum([np.array(CP[k])*y for k, y in self.y.items()], axis=0)
        self.R = RU*sum(y/M[k] for k, y in self.y.items())     # kJ/kg-K
    def cp(self, T):
        t = T/1000; c = self.c; return c[0]+t*(c[1]+t*(c[2]+t*c[3]))
    def h(self, T):                       # sensible enthalpy rel. to 298.15 K
        f = lambda T: (lambda t: 1000*(self.c[0]*t+self.c[1]*t**2/2+self.c[2]*t**3/3+self.c[3]*t**4/4))(T/1000)
        return f(T)-f(TREF)
    def so(self, T):                      # s_T^o = int cp/T dT
        t = T/1000; c = self.c
        return c[0]*np.log(t)+c[1]*t+c[2]*t**2/2+c[3]*t**3/3
    def T_isentropic(self, T1, pratio):   # s2-s1 = (so2-so1) - R ln(P2/P1) = 0
        tgt = self.so(T1)+self.R*np.log(pratio)
        return brentq(lambda T: self.so(T)-tgt, 150, 3000)
    def T_from_h(self, h):
        lo, hi = 200., 3000.
        if self.h(lo) > h: return lo
        if self.h(hi) < h: return hi
        return brentq(lambda T: self.h(T)-h, lo, hi)

def air_gas(): return Gas({'O2': .21*M['O2'], 'N2': .79*M['N2']})

def gt_cycle(rp, TIT, T1=TREF, P1=101.3, Pexh=105.0, ec=.86, et=.89, ef=.98, air=None):
    """Per kg air. Returns dict of states, work, f, phi."""
    air = air or air_gas()
    T2s = air.T_isentropic(T1, rp); h2 = air.h(T1)+(air.h(T2s)-air.h(T1))/ec
    T2 = air.T_from_h(h2); wc = h2-air.h(T1)
    n_air = 1/(.21*M['O2']+.79*M['N2'])   # kmol O2+N2 mixture per kg air (28.85 kg/kmol, consistent with air_gas())
    def prod_mass(f):
        nf = f/M['CH4']
        return {'CO2': nf*M['CO2'], 'H2O': 2*nf*M['H2O'],
                'O2': (.21*n_air-2*nf)*M['O2'], 'N2': .79*n_air*M['N2']}
    def resid(f):
        pg = Gas(prod_mass(f)); return h2+f*ef*LHV-(1+f)*pg.h(TIT)
    f_st = .21*n_air/2*M['CH4']
    f = brentq(resid, 1e-4, f_st*0.999)
    pg = Gas(prod_mass(f)); P3 = rp*P1
    T4s = pg.T_isentropic(TIT, Pexh/P3)
    h3 = pg.h(TIT); h4 = h3-et*(h3-pg.h(T4s)); T4 = pg.T_from_h(h4)
    wt = (1+f)*(h3-h4)
    return dict(T2s=T2s, T2=T2, T4s=T4s, T4=T4, f=f, phi=f/f_st, wc=wc, wt=wt,
                wnet=wt-wc, qin=f*ef*LHV, eta_gt=(wt-wc)/(f*LHV), prod=pg, h4=h4, P3=P3)

def quality(P, h):
    """Vapour quality; CoolProp returns -1 for single phase, so treat superheated exit as x = 1."""
    q = PS('Q','P',P,'H',h*1e3,'Water'); return q if 0 <= q <= 1 else 1.0

def rankine(Ps_bar, Ts, Pcond_bar, est=.85, ep=.80):
    Ps, Pc = Ps_bar*1e5, Pcond_bar*1e5
    h5 = PS('H','P',Ps,'T',Ts,'Water')/1e3; s5 = PS('S','P',Ps,'T',Ts,'Water')/1e3
    h6s = PS('H','P',Pc,'S',s5*1e3,'Water')/1e3; h6 = h5-est*(h5-h6s)
    h7 = PS('H','P',Pc,'Q',0,'Water')/1e3; s7 = PS('S','P',Pc,'Q',0,'Water')/1e3
    h8s = PS('H','P',Ps,'S',s7*1e3,'Water')/1e3; h8 = h7+(h8s-h7)/ep
    return dict(T5=Ts, h5=h5, s5=s5, h6s=h6s, h6=h6, h7=h7, s7=s7, h8=h8, h8s=h8s,
                x6s=quality(Pc,h6s), x6=quality(Pc,h6),
                wst=h5-h6, wp=h8-h7, wnet=h5-h6-(h8-h7), qH=h5-h8, eta=(h5-h6-(h8-h7))/(h5-h8),
                Tsat=PS('T','P',Ps,'Q',0,'Water'), hf=PS('H','P',Ps,'Q',0,'Water')/1e3,
                hg=PS('H','P',Ps,'Q',1,'Water')/1e3, T8=PS('T','P',Ps,'H',h8*1e3,'Water'))

def hrsg_solve(pg, mg, T4, r, dTpinch=10.):
    """Pinch at evaporator cold end (gas at Tsat+dTpinch) fixes steam flow; economizer balance gives stack T."""
    Tp = r['Tsat']+dTpinch
    ms = mg*(pg.h(T4)-pg.h(Tp))/(r['h5']-r['hf'])
    hs = pg.h(Tp)-ms*(r['hf']-r['h8'])/mg
    return ms, (pg.T_from_h(hs) if hs > pg.h(200) else 200.)

def plant(rp, TIT, Ps, Ts, Pcond, mair=100.0, TIT_max=1550., T4_max=650.+273.15,
          dTpinch=10., dTapp=5., Tstack_min=373.15, x_min=.88, phi_max=.5):
    """Ps, Pcond in bar; Ts, TIT in K. Returns dict with eta_cc, W_net, margins (>=0 feasible)."""
    g = gt_cycle(rp, TIT); pg = g['prod']; mg = mair*(1+g['f']); mf = mair*g['f']
    T4 = g['T4']; Tsat = PS('T','P',Ps*1e5,'Q',0,'Water')
    if Ts <= Tsat+1.0:                           # not superheated: invalid steam state -> infeasible, no cycle
        m = dict(TIT=TIT_max-TIT, T4=T4_max-T4, approach=T4-Ts-dTapp, superheat=Ts-Tsat-20.,
                 quality=-999., phi=phi_max-g['phi'], pinch=-999., stack=-999.)
        return dict(gt=g, feasible=False, margins=m, eta_cc=np.nan, Wnet=np.nan)
    r = rankine(Ps, Ts, Pcond)
    Tp = r['Tsat']+dTpinch                       # gas temp at evaporator cold end (pinch)
    out = dict(gt=g, rk=r)
    m = dict(TIT=TIT_max-TIT, T4=T4_max-T4, approach=T4-Ts-dTapp, superheat=Ts-r['Tsat']-20.,
             quality=r['x6']-x_min, phi=phi_max-g['phi'])
    if Tp >= T4 or Ts >= 1500:                   # no steam can be raised
        m.update(pinch=T4-Tp, stack=-999.); out.update(feasible=False, margins=m, eta_cc=np.nan, Wnet=np.nan); return out
    ms, Tstack = hrsg_solve(pg, mg, T4, r, dTpinch)
    WGT = mair*g['wnet']; WST = ms*r['wnet']
    Qcond = ms*(r['h6']-r['h7']); Qstack = mg*pg.h(Tstack)
    Qhrsg = ms*(r['h5']-r['h8']); Qmax = mg*(pg.h(T4)-pg.h(r['T8']))
    m.update(stack=Tstack-Tstack_min)
    # The evaporator pinch (Tsat+dTpinch at the evaporator cold end) is IMPOSED by construction in hrsg_solve, i.e. it is
    # always exactly active. The 'pinch' margin below is the economizer cold-end approach (stack gas - feedwater inlet - dTpinch).
    m['pinch'] = Tstack-r['T8']-dTpinch
    Qin = mf*LHV
    out.update(eta_cc=(WGT+WST)/Qin, Wnet=WGT+WST, w_spec=(WGT+WST)/mair, W_GT=WGT, W_ST=WST,
               ms=ms, Tstack=Tstack, T4=T4, Tp=Tp, eps_hrsg=Qhrsg/Qmax, work_ratio=WST/WGT,
               Q=dict(fuel=Qin*.98, W=WGT+WST, stack=Qstack, cond=Qcond),
               margins=m, feasible=all(v >= 0 for v in m.values()))
    out['balance_err'] = out['Q']['fuel']-(WGT+WST+Qstack+Qcond)
    out['P_stack_kPa'] = 105.0-3.0              # turbine exhaust 1.05 bar minus 3 kPa HRSG gas-side drop
    return out

def hrsg_profile(o, mair=100.0, dTpinch=10., dTapp=5.):
    """Independent HRSG check for a feasible plant() result. Walks the counter-flow exchanger from the hot end:
    superheater -> evaporator -> economizer, computing the gas temperature at every section boundary from that section's own
    energy balance (the evaporator-exit gas temperature is NOT assumed: it is recomputed and compared with the imposed pinch temperature).
    Returns dict(sections=[...], Tgas=[T4,Tx,Tp,Tstack], Tsteam=[Ts,Tsat,Tsat,T8], min_dT_K, evap_resid_K, ok, flags, Q_cum_MW).
    ok = no temperature cross anywhere AND evaporator dT >= dTpinch AND superheater hot-end approach >= dTapp."""
    g = o['gt']; pg = g['prod']; r = o['rk']; mg = mair*(1+g['f']); ms = o['ms']; T4 = o['T4']; Ts = r['T5']; Tsat = r['Tsat']
    Q_sh = ms*(r['h5']-r['hg']); Q_ev = ms*(r['hg']-r['hf']); Q_ec = ms*(r['hf']-r['h8'])      # kW
    Tx = pg.T_from_h(pg.h(T4)-Q_sh/mg)                           # gas leaving superheater = entering evaporator
    Tp_chk = pg.T_from_h(pg.h(Tx)-Q_ev/mg)                       # gas leaving evaporator, from the evaporator balance
    Tp = Tp_chk                                                  # use the recomputed value for every dT below
    Tst = pg.T_from_h(pg.h(Tp)-Q_ec/mg) if pg.h(Tp)-Q_ec/mg > pg.h(200.) else 200.
    T8 = r['T8']
    secs = [dict(section='superheater', Q_MW=Q_sh/1e3, gas_in=T4, gas_out=Tx, steam_in=Tsat, steam_out=Ts, dT_hot=T4-Ts, dT_cold=Tx-Tsat),
            dict(section='evaporator', Q_MW=Q_ev/1e3, gas_in=Tx, gas_out=Tp, steam_in=Tsat, steam_out=Tsat, dT_hot=Tx-Tsat, dT_cold=Tp-Tsat),
            dict(section='economizer', Q_MW=Q_ec/1e3, gas_in=Tp, gas_out=Tst, steam_in=T8, steam_out=Tsat, dT_hot=Tp-Tsat, dT_cold=Tst-T8)]
    mins = min(min(s['dT_hot'], s['dT_cold']) for s in secs)
    unclamped = pg.h(Tp)-Q_ec/mg > pg.h(200.)               # hrsg_solve floors the stack at 200 K; a floored value would hide an energy-balance problem
    flags = dict(no_cross=mins > 0, stack_not_clamped=unclamped, evap_pinch=secs[1]['dT_cold'] >= dTpinch-1e-6 and secs[1]['dT_hot'] >= dTpinch-1e-6,
                 sh_approach=secs[0]['dT_hot'] >= dTapp, stack_matches=abs(Tst-o['Tstack']) < 1e-3)
    Qc = np.cumsum([0, Q_ec, Q_ev, Q_sh])/1e3
    return dict(sections=secs, Tgas=[T4, Tx, Tp, Tst], Tsteam=[Ts, Tsat, Tsat, T8], min_dT_K=mins, evap_resid_K=Tp_chk-o['Tp'],
                ok=all(flags.values()), flags=flags, Q_cum_MW=Qc)


if __name__ == "__main__":
    r = plant(15, 1400, 30, 723.15, 0.075)
    print(f"Sample plant rp=15, TIT=1400 K, 30 bar, 723.15 K, 0.075 bar: eta_cc = {r['eta_cc']*100:.2f} %  Wnet = {r['Wnet']/1e3:.2f} MW  feasible = {r['feasible']}")
    print(f"work ratio ST/GT = {r['work_ratio']:.3f}   HRSG effectiveness = {r['eps_hrsg']:.3f}   stack = {r['Tstack']-273.15:.1f} C")
    print("constraint margins:", {k: round(v, 3) for k, v in r['margins'].items()})
