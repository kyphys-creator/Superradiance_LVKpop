"""Read out/e25_hole_sample.json: per node, how the cloud looks where the solver stops, and whether the kinetic model is
still valid there (BGLS A14: x = Gamma_k tau_X << 1; largest per-particle rate against mu and the 322-211 level spacing;
occupation against the collapse threshold, BGLS eq. 88 for 211, scaled to 322 and 433 by the peak density of the level:
factors 9.35 and 43.2, my own estimate from hydrogenic wave functions)."""
import json, sys, os
import numpy as np
sys.path.insert(0, os.getcwd())
import si
rows = [r for r in json.load(open("out/e25_hole_sample.json")) if "error" not in r]
FAC = {"211": 1.0, "322": 9.35, "433": 43.2}
rows.sort(key=lambda r: (r["alpha"], r["lf"]))
print("alpha  lf    M  L | production: why, range | reached here | chi (211 crit) | fastest swing: level, e-folds, period/t | plain step/t | x(A14)  rate/mu  rate/spacing | eps/eps_collapse 322, 433 | class")
out = []
for r in rows:
    if r.get("cls") == "solved":
        print("%.3f %5.2f %3g %2d | %-8s %.2g | solved to the end with the default setting alone" % (r["alpha"], r["lf"], r["M"], r["levels"], r["prod_reason"], r["prod_tv"])); out.append((r, "solved")); continue
    f = 10 ** r["lf"]; ecrit = 1024 * np.pi * f ** 2 / (9 * r["alpha"] ** 3 * si.MPL_GEV ** 2)
    eps = {k: np.exp(v) / r["M"] ** 2 for k, v in r["lnn"].items()}
    ratio = {k: eps[k] / (ecrit * FAC[k]) for k in ("322", "433") if k in eps}
    sw = r["plain"]["swings"]; fast = {k: v for k, v in sw.items() if v["period_over_t"] < 1e-2}
    if fast:
        lv = max(fast, key=lambda k: fast[k]["amp"]); s = "%s %5.0f %.1e" % (lv, fast[lv]["amp"], fast[lv]["period_over_t"])
    else:
        s = "none            "
    broken = r["x"] >= 0.1 or max(ratio.values(), default=0) >= 1 or r["rate_over_spacing"] >= 1
    cls = ("model breaks" if broken else "model holds") + ("; sawtooth" if fast else ("; plain passes" if r["plain"]["status"] == "finished" else ("; small steps" if r["plain"]["step_over_t"] < 1e-5 else "; other")))
    out.append((r, cls))
    print("%.3f %5.2f %3g %2d | %-8s %.2g | %.2g | %.4f (%.4f) | %s | %.1e | %8.2g %8.2g %8.2g | %s | %s" % (
        r["alpha"], r["lf"], r["M"], r["levels"], r["prod_reason"], r["prod_tv"], r["tau_state"], r["chi"], r["crit"][0], s, r["plain"]["step_over_t"],
        r["x"], r["rate_mu"], r["rate_over_spacing"], " ".join("%s %.2g" % kv for kv in ratio.items()), cls))
from collections import Counter
print("\nclasses:", dict(Counter(c for _, c in out)))
print("model breaks, by lf:", dict(Counter(round(r["lf"], 2) for r, c in out if c.startswith("model breaks"))))
print("model holds, by lf:", dict(Counter(round(r["lf"], 2) for r, c in out if c.startswith("model holds") or c == "solved")))
