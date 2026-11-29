"""Read out/e25_holem1_sample.json (piece -1 version of hole_sample_read.py): per node, how the cloud looks where the solver
stops, and whether the kinetic model is still valid there (BGLS A14: x = Gamma_k tau_X << 1; largest per-particle rate
against mu and the 322-211 level spacing; occupation against the collapse threshold, BGLS eq. 88 for 211, scaled to 322
and 433 by the peak density of the level: factors 9.35 and 43.2, my own estimate from hydrogenic wave functions)."""
import json, sys, os
from collections import Counter
import numpy as np
sys.path.insert(0, os.getcwd())
import si
rows = [r for r in json.load(open("out/e25_holem1_sample.json")) if "error" not in r]
errs = [r for r in json.load(open("out/e25_holem1_sample.json")) if "error" in r]
FAC = {"211": 1.0, "322": 9.35, "433": 43.2}
rows.sort(key=lambda r: (r["alpha"], r["lf"]))
print("%d nodes (%d errors)" % (len(rows), len(errs)))
print("alpha  lf    sigma M  | production: why, range | reached here | natal chi -> chi at the state (433 crit) | levels (ln N) | fastest swing: level, e-folds, period/t | plain step/t | x(A14) rate/mu rate/spacing | eps/eps_collapse | class")
out = []
for r in rows:
    if r.get("cls") == "solved":
        print("%.3f %5.2f %.3f %3g | %-8s %.2g | solved to the end with the default setting alone" % (r["alpha"], r["lf"], r["sigma"], r["M"], r["prod_reason"], r["prod_tv"])); out.append((r, "solved")); continue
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
    top = sorted(r["lnn"].items(), key=lambda kv: -kv[1])[:4]
    print("%.3f %5.2f %.3f %3g | %-8s %.2g | %.2g | %.4f -> %.4f (%.4f) | %s | %s | %.1e | %8.2g %8.2g %8.2g | %s | %s" % (
        r["alpha"], r["lf"], r["sigma"], r["M"], r["prod_reason"], r["prod_tv"], r["tau_state"], r["chi0"], r["chi"], r["crit"][2],
        " ".join("%s %.0f" % kv for kv in top), s, r["plain"]["step_over_t"],
        r["x"], r["rate_mu"], r["rate_over_spacing"], " ".join("%s %.2g" % kv for kv in ratio.items()), cls))
print("\nclasses:", dict(Counter(c for _, c in out)))
print("model breaks, by lf:", dict(Counter(round(r["lf"], 2) for r, c in out if c.startswith("model breaks"))))
print("model holds, by lf:", dict(Counter(round(r["lf"], 2) for r, c in out if c.startswith("model holds") or c == "solved")))
print("here vs production (tau reached here / production range): ", ["%.2g" % (r["tau_state"] / max(r["prod_tv"], 1e-300)) for r, _ in out])
print("spin change at the state (natal - chi): ", ["%.1e" % (r["chi0"] - r["chi"]) for r, _ in out if "chi" in r])
