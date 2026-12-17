"""Single reproducible driver: runs the whole project in order.   python run_everything.py
Order: validation -> Part B (DOE + RSM) -> Part C (GA, sensitivity, Pareto) -> Part D (plots) -> Part E (refined Pareto) -> Part F (evidence checks).  Takes several minutes."""
import subprocess, sys, time
STEPS = [('Validation tests',            [sys.executable, '-m', 'pytest', '-q', 'check_plant_model.py']),
         ('Validation table (csv)',      [sys.executable, 'check_plant_model.py']),
         ('Part B: LHS DOE + RSM',       [sys.executable, 'step1_try_500_designs.py']),
         ('Part C: GA / sensitivity / Pareto', [sys.executable, 'step2_find_best_design.py']),
         ('Part D: report plots',        [sys.executable, 'step3_draw_graphs.py']),
         ('Part E: Pareto refinement, GA seeds, knee point', [sys.executable, 'step4_find_best_tradeoffs.py']),
         ('Part F: margins, HRSG profile, surrogate boundary errors, Pareto recommendation', [sys.executable, 'step5_final_checks.py']),
         ('Part G: T-s / T-Q diagrams of the recommended knee point', [sys.executable, 'step6_draw_final_design.py'])]
for name, cmd in STEPS:
    print(f'\n######## {name} ########', flush=True); t = time.time()
    if subprocess.run(cmd).returncode != 0: sys.exit(f'FAILED at step: {name}')
    print(f'-- done in {time.time()-t:.0f} s', flush=True)
print('\nAll steps finished. Results: model_check_results.csv, test_designs_500.csv, shortcut_model_accuracy.csv, what_affects_efficiency_most.csv, best_design_summary.csv, best_tradeoff_*.csv/png, best_tradeoff_curve_final.png, repeat_runs_check.csv, summary_tradeoff_results.txt, diagram_*.png, gas_turbine_efficiency_vs_pressure.png, summary_final_checks.txt, safety_limits_best_design.csv, heat_recovery_temperature_plot.png, final_design_recommendation.csv, diagram_final_chosen_design.png')
