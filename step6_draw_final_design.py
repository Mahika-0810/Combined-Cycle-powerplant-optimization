"""Part G: T-s / T-Q diagrams of the RECOMMENDED design (Pareto knee point), so the presentation's 'optimum' figure matches the recommendation.
Needs best_tradeoff_designs_final.csv (partE) and CoolProp.  Run: python step6_draw_final_design.py   Output: diagram_final_chosen_design.png
It reuses diagrams() from step3_draw_graphs.py by executing that file up to (not including) its driver lines."""
import numpy as np, pandas as pd
src = open('step3_draw_graphs.py').read().split("diagrams((15, 1400")[0]
exec(compile(src, 'step3_draw_graphs.py', 'exec'))
pf = pd.read_csv('best_tradeoff_designs_final.csv')
e = (pf.eta - pf.eta.min()) / (pf.eta.max() - pf.eta.min()); w = (pf.Wnet - pf.Wnet.min()) / (pf.Wnet.max() - pf.Wnet.min())
k = pf.iloc[int(np.argmax(((e + w - 1) / np.sqrt(2)).values))]            # same knee definition as step4_find_best_tradeoffs.py / step5_final_checks.py
diagrams((k.rp, k.TIT, k.Ps, k.Ts, k.Pcond), 'KNEE POINT (recommended)', 'diagram_final_chosen_design.png')
print('saved diagram_final_chosen_design.png')
