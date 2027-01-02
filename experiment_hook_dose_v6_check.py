"""v6 calibration check on the sweep snapshots (0.5B, 2027-01-03).

Same 8 seeds x romance/revenge snapshots as the sweep; measures
p_watch at the v6 calibrated multiplier (v5_mult x calibration,
v5_mult as recorded rounded to 3dp) and compares against the
sweep's grid values at 0.9 (peak) and 1.0 (baseline dose).
"""
import json, sys
sys.path.insert(0, "/home/hatch/workspace/ai-hongguo")
from experiment_hook_dose_sweep import snapshot, _prob, model, SEEDS, GENRES
from vector_drama import VectorInjector
from fidelity import HOOK_DOSE_CALIBRATION

sweep = {(r["seed"], r["genre"]): r for r in
         json.load(open("results_hook_dose_sweep.json"))["rows"]}
rows = []
with VectorInjector(model, 12) as inj:
    for s in range(SEEDS):
        for genre in GENRES:
            base, amp, unit, v5_mult, noise = snapshot(s, genre)
            ref = sweep[(s, genre)]
            assert v5_mult == ref["v5_mult"], (s, genre, v5_mult, ref)
            v6_mult = v5_mult * HOOK_DOSE_CALIBRATION[genre]
            pw = round(_prob(base, inj, amp * v6_mult * unit), 4)
            row = {"seed": s, "genre": genre, "v5_mult": v5_mult,
                   "v6_mult": round(v6_mult, 3), "pw_v6": pw,
                   "pw_grid_0.9": ref["pw"]["0.9"],
                   "pw_grid_1.0": ref["pw"]["1.0"]}
            rows.append(row)
            print(row, flush=True)
summary = {}
for genre in GENRES:
    rs = [r for r in rows if r["genre"] == genre]
    n = len(rs)
    summary[genre] = {
        "n": n,
        "mean_pw_v6": round(sum(r["pw_v6"] for r in rs) / n, 4),
        "mean_pw_grid_0.9": round(sum(r["pw_grid_0.9"] for r in rs) / n, 4),
        "mean_pw_grid_1.0": round(sum(r["pw_grid_1.0"] for r in rs) / n, 4),
        "v6_ge_grid_0.9_minus_0.01": sum(
            r["pw_v6"] >= r["pw_grid_0.9"] - 0.01 for r in rs),
        "v6_gt_grid_1.0": sum(r["pw_v6"] > r["pw_grid_1.0"] for r in rs)}
res = {"model": "Qwen/Qwen2.5-0.5B-Instruct",
       "design": "v6 calibrated multiplier measured on the same "
                 "snapshots as results_hook_dose_sweep.json; "
                 "grid 0.9/1.0 reused from sweep",
       "calibration": {k: round(v, 4)
                       for k, v in HOOK_DOSE_CALIBRATION.items()},
       "summary": summary, "rows": rows}
json.dump(res, open("results_hook_dose_v6_check.json", "w"),
          ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False))
