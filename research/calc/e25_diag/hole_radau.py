"""Does an A-stable method step over the fast, weakly damped modes?  From a stuck state, integrate the plain equations with
LSODA, BDF and Radau (rtol 1e-8) for a bounded number of calls and compare how far the age advances and the spin reached.
usage (research/calc): hole_radau.py <series npz> <max calls> [target dt/t]"""
import os, sys, time, warnings
import numpy as np
sys.path.insert(0, os.getcwd()); warnings.simplefilter("ignore")
import kinn, reftab8 as R8, sr
from scipy.integrate import LSODA, BDF, Radau
fn, cap = sys.argv[1], int(float(sys.argv[2])); target = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
z = np.load(fn); names = [str(x) for x in z["names"]]
p, ia, js, kf, il = (int(x) for x in z["key"]); a_, sig, f, M0, cs, chi0 = R8.node_params(p, ia, js, kf, il); mu = float(z["mu"])
S = R8._system(len(names)); N = S.nl
fr = kinn.make_rhs(S, M0, mu, f, gw=True)
t0, y0 = float(z["t"][0]), z["y"][0].copy()
print("%s alpha %.3f lf %.2f M %g tau %.3g chi %.5f; target dt/t = %g" % (os.path.basename(fn), a_, np.log10(f), M0, t0 * mu / sr.YR, y0[N + 1] / y0[N] ** 2, target))
for nm, cls, kw in (("LSODA", LSODA, {}), ("BDF", BDF, {}), ("Radau", Radau, {})):
    cnt = [0]
    def g(t, y):
        cnt[0] += 1
        return fr(t, y)
    w = time.time()
    try:
        sol = cls(g, t0, y0, t0 * (1 + target), rtol=1e-8, atol=1e-12, **kw)
        steps = 0
        while sol.status == "running" and cnt[0] < cap:
            sol.step(); steps += 1
        y1 = sol.y
        print("  %-6s status %-8s steps %6d calls %7d  dt/t %.3g  chi %.6f  ln n: %s  (%.0f s)" % (nm, sol.status, steps, cnt[0], (sol.t - t0) / t0, y1[N + 1] / y1[N] ** 2,
              " ".join("%s %.3f" % (names[i], y1[i]) for i in range(N) if y0[i] > y0[:N].max() - 60), time.time() - w), flush=True)
    except Exception as e:
        print("  %-6s failed: %s" % (nm, repr(e)[:150]), flush=True)
