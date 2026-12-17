

# Surrogate-assisted optimisation of a methane-fired combined cycle (ME3160 Project 1)

Brayton topping cycle (variable-cp ideal gas, Borgnakke & Sonntag Table A.6) + single-pressure HRSG + Rankine bottoming cycle (CoolProp water).
Five design variables: pressure ratio `rp`, turbine inlet temperature `TIT`, steam drum pressure `Ps`, superheat temperature `Ts`, condenser pressure `Pcond`.
Goal: maximise overall efficiency `eta_cc` (air flow 100 kg/s) subject to six hard constraints (TIT, HRSG-inlet gas temperature, stack temperature, evaporator pinch / superheater approach, steam exit quality, equivalence ratio).

## Quick start
```
pip install -r requirements.txt
python run_everything.py
```
Or step by step:

| File | Purpose | Main outputs |
|---|---|---|
| `plant_model.py` | **Part A** direct model: `plant(rp, TIT, Ps, Ts, Pcond)` returns eta_cc, Wnet, constraint margins, feasibility | - |
| `check_plant_model.py` | Checks 1-3 against the hand-traceable baseline (`python -m pytest -s check_plant_model.py`) | `model_check_results.csv` |
| `step1_try_500_designs.py` | **Part B** 500-point Latin Hypercube DOE, quadratic RSM + ANOVA, 80/20 hold-out metrics | `test_designs_500.csv`, `shortcut_model_accuracy.csv`, `what_affects_efficiency_most.csv`, `shortcut_vs_real_*.png` |
| `step2_find_best_design.py` | **Part C** GA (pymoo) on the surrogate, direct-model verification and adaptive refinement, HRSG-limit sensitivity (500-700 C), direct-model reference optimum, NSGA-II Pareto front | `best_design_summary.csv`, `best_tradeoff_designs_first.csv`, `best_tradeoff_curve_first.png` |
| `step3_draw_graphs.py` | GT efficiency vs rp, T-s and T-Q diagrams at baseline and optimum | `gas_turbine_efficiency_vs_pressure.png`, `diagram_*.png` |
| `step4_find_best_tradeoffs.py` | **Part E** adaptive refinement of the Pareto front (surrogate NSGA-II -> direct verification -> refit, until surrogate error <= 0.2 pp), 8-seed GA spread, knee-point operating choice, active variable bounds | `best_tradeoff_designs_final.csv`, `best_tradeoff_curve_final.png`, `tradeoff_curve_improvement_log.csv`, `repeat_runs_check.csv`, `summary_tradeoff_results.txt` |
| `step5_final_checks.py` | **Part F** evidence for the report: constraint margins and active constraints (kept separate from variables at bounds), independent HRSG temperature profile at all three sections plus T-Q plot and design-space sweep, DE reference vs GA feasibility, surrogate false-feasible counts near constraint boundaries, quantitative knee-vs-max-efficiency Pareto comparison | `summary_final_checks.txt`, `safety_limits_best_design.csv`, `heat_recovery_temperatures.csv`, `heat_recovery_temperature_plot.png`, `heat_recovery_design_sweep.csv`, `shortcut_errors_near_limits.csv`, `final_design_recommendation.csv` |
| `step6_draw_final_design.py` | **Part G** T-s / T-Q diagrams of the recommended Pareto-knee design | `diagram_final_chosen_design.png` |
| `run_everything.py` | Single reproducible driver for everything above | - |

## Model notes
* Gas: mixture cp from mass-fraction-weighted species polynomials; isentropic steps solve `s°(T2) - s°(T1) = R ln(P2/P1)` (no constant k). Fuel/air ratio from the combustor energy balance with combustor efficiency 0.98 (LHV 50 MJ/kg).
* HRSG: evaporator pinch fixed at 10 K above T_sat fixes the steam flow (so the 10 K evaporator pinch is ALWAYS active by construction; the `pinch` margin in the DOE is the economizer cold-end approach, stack gas - feedwater inlet - 10 K, and is practically redundant with the 100 C stack limit). The 3 kPa gas-side pressure drop takes the exhaust from 105 kPa to a 102 kPa stack state (reported as `P_stack_kPa`, above ambient) and does not change any ideal-gas enthalpy, so it does not affect eta_cc; the coupling of HRSG back-pressure to turbine exhaust pressure is not modelled; the economizer outlet gives the stack temperature. HRSG effectiveness = Q_recovered / Q_max (enthalpy basis, gas inlet to feed-water inlet).
* Steam turbine exit quality uses `x = 1` when the expansion ends superheated (CoolProp returns -1 for single-phase states).
* Ts is sampled in 500-900 K; the superheat (>= Tsat + 20 K) and approach (>= 5 K) rules are enforced as constraints.
* The surrogate uses the 650 C HRSG-inlet limit; other limits shift the T4 margin by the temperature difference (exact, since the margin is linear in the limit).

## Validation (see `model_check_results.csv`)
Check 4 (published example, Borgnakke & Sonntag Problem 12.110: steam bottoming cycle on 175 kg/s of 600 C exhaust, 20 K pinch) tests the HRSG pinch logic against a table-based hand calculation using the textbook's constant cp = 1.004; the same routine with variable cp gives 26.65 kg/s and 133.0 C instead of 24.84 kg/s and 138.9 C. Check 5 (Borgnakke & Sonntag Problem 12.114, a full Brayton + Rankine combined cycle: rp = 14, 60 MW heat input, T3 = 1250 C, HRSG gas exit 200 C, steam 12.5 MPa / 500 C / 10 kPa) compares the code with a closed-form cold-air hand solution; with constant cp it gives eta_cc = 64.2 %, m_air = 67.2 kg/s, m_steam = 5.23 kg/s, with variable cp 63.3 %, 59.2 kg/s, 6.19 kg/s. Check 6 compares the same problem with the printed book answer (58.3 kg/s, 6.259 kg/s, eta = 0.634): the variable-cp model gives 59.2 kg/s (+1.6 %), 6.19 kg/s (-1.1 %), 0.633 (-0.1 %); the small flow differences come from the A.6 polynomial being used outside its ~1200 K rating (T3 = 1523 K) versus the book's A.7 table. **Official tolerances are applied to every row, none relaxed: 0.5 % on all Check-1 gas-side rows and 0.1 % on all Check-2 steam-side rows.** Check 1 uses the same air model as the plant (21 % O2 / 79 % N2 by mole, species Table A.6 polynomials); the earlier single-species 'AIR' polynomial gave 0.68 % (Pr3), 0.88 % (wnet) and 0.58 % (qh), whereas the mixture meets 0.5 % on every row (max about 0.42 %). Checks 4-6 are additional diagnostic comparisons against textbook examples (0.5 %, and 2 % on the Check-6 flows where the book uses Table A.7 and the A.6 polynomial is used beyond its ~1200 K rating). Check 3 (energy balance) is computed independently from state temperatures (compressor/turbine work from enthalpies, steam flow re-derived from the gas-side HRSG heat release, stack and condenser heat from separate terms), not from the model's own heat dictionary.

## Reproducibility
All random sampling and GA runs use fixed seed 42. Tested with Python 3.12 and 3.14.

Surrogate choice: quadratic RSM + ANOVA (the support material asks for one of RSM/ANN).
