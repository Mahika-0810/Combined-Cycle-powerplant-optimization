# Interpretation notes (for the report / slides) — all numbers come from the CSVs in this folder

## Optimum (HRSG inlet limit 650 C)
* Direct-model reference optimum (differential evolution on the physics model): **eta_cc = 53.93 %**, rp ≈ 16.1, TIT = 1500 K, Ps ≈ 60 bar, Ts ≈ 851 K, Pcond = 0.05 bar.
* Surrogate-GA optimum, direct-verified: 53.83 % (first run) / 53.90-53.91 % (8 seeds on the refined surrogate, spread 0.006 pp). Gap surrogate vs direct < 0.05 pp -> no adaptive refinement was needed for the single-objective case (limit is 0.2 pp).
* The efficiency surface is very flat near the optimum: different (rp, Ps, Ts) combinations differ by < 0.1 pp. Do not over-interpret the exact location of x*.

## Which constraints / bounds are active (see `summary_tradeoff_results.txt`)
* Constraint activity: **superheater approach (Ts <= T4 - 5 K)** is the only binding *inequality* at 600-700 C; **T4 limit also binds at 550 and 500 C**.
* Variable bounds active at every optimum: **TIT = 1500 K (upper)** and **Pcond = 0.05 bar (lower)**. TIT's 1550 K material limit is therefore *not* what stops the optimiser — the design-space ceiling is.
* The 10 K evaporator pinch is always active by construction (it fixes the steam flow).
* The 650 C HRSG-inlet limit is **not active**: T4 ≈ 549 C at the optimum, and eta_cc is identical at 650 and 700 C.

## HRSG-limit sensitivity (`best_design_summary.csv`)
| limit | eta_direct | note |
|---|---|---|
| 500 C | 53.39 % | T4 + approach active, ~0.5 pp loss |
| 550 C | 53.81 % | T4 + approach active |
| 600 C | 53.84 % | only approach active — tightening to 600 C costs ~0 |
| 650 C | 53.83 % | baseline |
| 700 C | 53.83 % | relaxing buys nothing |
**Materials conclusion:** carbon-steel HRSG tube limit is not where money should go (650 -> 700 C gains 0.00 pp; 650 -> 600 C loses ~0). Gains come from raising TIT capability (blade/coating/cooling) and from a colder condenser (Pcond), both at their bounds.

## ANOVA (`what_affects_efficiency_most.csv`, quadratic RSM on eta)
TIT alone explains ~80 % of the sum of squares; next: rp×TIT (5.7 %), rp (3.1 %), Pcond (2.4 %), rp² (2.1 %). Ts and Ps matter little individually (<0.4 %) — consistent with the flat optimum.

## Surrogate quality
* Held-out (20 %, n≈94-100): eta R² = 0.995, RMSE = 0.21 pp (about the size of the 0.2 pp acceptance gap, so the surrogate is only just accurate enough — hence the direct-model re-evaluation).
* Wnet R² = 0.9998 (RMSE 0.12 MW); margins R² 0.99-0.9999.
* Why/where it fails: eta is a smooth quantity but the HRSG introduces kinks (pinch location, superheat/approach limit, region where no steam cycle exists -> NaN rows) that a global quadratic cannot capture; error grows near constraint boundaries and at the corners of the 5-D box, which is exactly where the optimum sits (TIT, Pcond at bounds).

## Pareto front (`best_tradeoff_designs_final.csv`, `best_tradeoff_curve_final.png`, `tradeoff_curve_improvement_log.csv`)
* First NSGA-II run: surrogate front was off by up to **0.38 pp** in eta (> 0.2 pp tolerance) and only 24 direct-verified non-dominated points. After one adaptive round (100 verified designs added, refit): max error **0.098 pp**, 82 non-dominated verified designs.
* Verified front: eta 53.62-53.93 %, Wnet 55.7-59.9 MW — trading **0.3 pp of efficiency buys ~4 MW (≈ 7 %) more net power**.
* The single-objective optimum (54.4 MW, 53.91 %) is *dominated* by the front: because eta is so flat, designs with the same eta but ~1.5 MW more power exist.
* Suggested operating choice = knee point: rp ≈ 13.4, TIT = 1500 K, Ps = 60 bar, Ts ≈ 881 K, Pcond = 0.05 bar -> eta ≈ 53.86 %, Wnet ≈ 57.9 MW (loses ~0.07 pp vs max-eta, gains ~3.5 MW). Smaller machinery per MW is the capital-cost argument.

## Honest limitations to state
* Table A.6 cp polynomials are rated to ~1200 K; used up to 1500 K (spec-mandated) -> the optimiser works up to TIT = 1500 K with extrapolated cp. Check 1 now uses the plant's O2/N2 air mixture and meets the official 0.5 % tolerance on every row (max about 0.42 %); no tolerance is relaxed. Extrapolation error at 1500 K is not covered by Check 1 (T3 = 1400 K).
* 3 kPa gas-side pressure drop does not change ideal-gas enthalpies in this model (affects only stack pressure).
* Ts sampled 500-900 K rather than "Tsat+20 K -> HRSG limit"; points below Tsat+20 K are labelled infeasible.
* Surrogate is a single quadratic RSM (support material: one of RSM/ANN is required).

* The efficiency-optimum is a design-space-bound result (TIT and Pcond at bounds); real plants need blade cooling/cooling-system cost trade-offs not modelled here. The knee point is a trade-off recommendation, not the efficiency-maximising design (see `final_design_recommendation.csv`).
