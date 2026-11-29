"""What does the cloud do where the solver stops?  Take the state of a stuck node at its last jump (saved trace of the
averaging solver) and integrate the plain kinetic equations (no averaging, LSODA rtol 1e-8) for a bounded number of calls,
keeping every step.  usage (from research/calc): hole_series.py <diag pkl> <levels> <max calls> <out npz>"""
import os, pickle, sys, time, warnings
import numpy as np
sys.path.insert(0, os.getcwd())
warnings.simplefilter("ignore")
import kinn, reftab8 as R8, sr
from scipy.integrate import LSODA
pkl, lev, cap, out = sys.argv[1], int(sys.argv[2]), int(float(sys.argv[3])), sys.argv[4]
p, ia, js, kf, il = (int(x) for x in os.path.basename(pkl).split("_")[1:6])
a, sig, f, M, cs, chi0 = R8.node_params(p, ia, js, kf, il)
mu = a / sr.alpha_of(M, 1.0)
S = R8._system(lev); N = S.nl
tr = pickle.load(open(pkl, "rb"))["trace"]
ev = [e for e in tr if "y_end" in e]
e = ev[-1]
t0, y0 = float(e["t"]), np.array(e["y_end"], float)
fr = kinn.make_rhs(S, M, mu, f, gw=True)
sol = LSODA(fr, t0, y0, t0 * 10.0, rtol=1e-8, atol=1e-12)
T, Y = [t0], [y0.copy()]
w0 = time.time()
while sol.status == "running" and sol.nfev < cap:
    msg = sol.step()
    T.append(sol.t); Y.append(sol.y.copy())
T, Y = np.array(T), np.array(Y)
np.savez(out, t=T, y=Y, t0=t0, mu=mu, M=M, f=f, alpha=a, chi0=chi0, names=np.array([kinn.name(l) for l in S.levels]), nfev=sol.nfev, key=np.array([p, ia, js, kf, il]))
print("%s: alpha %.3f lf %.2f M %g; start tau %.4g chi %.4f; %d steps, %d calls, %.0f s, status %s; advanced dt/t = %.3g" % (
    os.path.basename(pkl), a, np.log10(f), M, t0 * mu / sr.YR, y0[N + 1] / y0[N] ** 2, len(T), sol.nfev, time.time() - w0, sol.status, (T[-1] - t0) / t0), flush=True)
