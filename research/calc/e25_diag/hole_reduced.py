"""Prototype: integrate the kinetic equations with the sawtooth level (211) removed by the sliding-mode condition.
211 sits on the surface s(y) = d ln n_211/dt = 0 with a mean occupancy lam(y) >= 0 that keeps ds/dt = 0:
    dy/dt = F0(y) + lam G(y),   lam = -(grad s . F0 + kappa s) / (grad s . G)
F0: right-hand side with 211 negligible; G: response of the others per unit n_211; kappa pulls back to the surface.
Compare, from the same stuck state, how far the age advances for the same number of calls (plain equations vs reduced).
usage (research/calc): hole_reduced.py <series npz> <max calls> <target dt/t>"""
import os, sys, time, warnings
import numpy as np
sys.path.insert(0, os.getcwd()); warnings.simplefilter("ignore")
import kinn, reftab8 as R8, sr
from scipy.integrate import LSODA
fn, cap, target = sys.argv[1], int(float(sys.argv[2])), float(sys.argv[3])
z = np.load(fn); t, y, names = z["t"], z["y"], [str(x) for x in z["names"]]
p, ia, js, kf, il = (int(x) for x in z["key"]); a_, sig, f, M0, cs, chi0 = R8.node_params(p, ia, js, kf, il); mu = float(z["mu"])
S = R8._system(len(names)); N = S.nl; i1 = names.index("211")
fr = kinn.make_rhs(S, M0, mu, f, gw=True)
cnt = [0]
def F(tt, yy):
    cnt[0] += 1
    return fr(tt, yy)
# start: time average of the series over whole periods (the state on the surface)
v = y[:, i1]; d = np.diff(v); pk = np.flatnonzero((d[:-1] > 0) & (d[1:] <= 0)) + 1; pk = [k for k in pk if v[k] > v.max() - 5]
k0, k1 = pk[1], pk[-1]; w = np.gradient(t[k0:k1 + 1]); y0 = (y[k0:k1 + 1] * w[:, None]).sum(0) / w.sum(); t0 = float(t[k0])
meas = (y[k1] - y[k0]) / (t[k1] - t[k0])
others = [j for j in range(N + 2) if j != i1]
LOFF, LON = -100.0, -45.0
def parts(tt, yy):
    """F0, G, s, grad s at state yy (211 entry ignored)."""
    y_ = yy.copy(); y_[i1] = LOFF
    F0 = F(tt, y_); s = F0[i1]
    yl = y_.copy(); yl[i1] = LON
    G = (F(tt, yl) - F0) / np.exp(LON)
    grad = np.zeros(N + 2)
    for j in others:
        h = 1e-6 if j < N else 1e-8 * y_[j]
        yp = y_.copy(); yp[j] += h
        grad[j] = (F(tt, yp)[i1] - s) / h
    F0[i1] = 0.0; G[i1] = 0.0
    return F0, G, s, grad
F0, G, s, grad = parts(t0, y0)
kappa = 50.0 * abs(np.dot(grad, F0)) / max(abs(grad[others]).max() * 1e-6, 1e-300)   # pull-back rate: restores s within 1e-6 in ln n
state = dict(lam=[], neg=0)
def R(tt, yy):
    F0, G, s, grad = parts(tt, yy)
    den = np.dot(grad, G)
    lam = -(np.dot(grad, F0) + kappa * s * 0.0) / den if den != 0 else 0.0
    # keep on the surface: s is corrected through the level it is most sensitive to (a Newton pull-back in lam)
    lam += -(1e-3 * s / max(abs(den), 1e-300)) * np.sign(den) * 0.0
    if lam < 0:
        state["neg"] += 1; lam = 0.0
    state["lam"].append(lam)
    out = F0 + lam * G
    out[i1] = 0.0
    return out
print("%s alpha %.3f lf %.2f M %g tau %.4g chi %.5f | s at start %.3g /s, lam %.3g" % (os.path.basename(fn), a_, np.log10(f), M0, t0 * mu / sr.YR, y0[N + 1] / y0[N] ** 2, s, -np.dot(grad, F0) / np.dot(grad, G)))
cnt[0] = 0; w0 = time.time()
sol = LSODA(R, t0, y0, t0 * (1 + target), rtol=1e-8, atol=1e-12)
steps = 0; hist = [(t0, y0.copy())]
while sol.status == "running" and cnt[0] < cap:
    sol.step(); steps += 1
    if steps % 50 == 0: hist.append((sol.t, sol.y.copy()))
y1 = sol.y; hist.append((sol.t, y1.copy()))
yq = y1.copy(); yq[i1] = LOFF
np.savez(fn.replace("hole_series_", "hole_reduced_"), t=sol.t, y=y1, t0=t0, y0=y0, lam=state["lam"][-1])
print("  reduced: status %s, steps %d, calls %d, %.0f s; advanced dt/t = %.3g (plain equations: %.3g in %d calls)" % (sol.status, steps, cnt[0], time.time() - w0, (sol.t - t0) / t0, (t[-1] - t[0]) / t[0], int(z["nfev"])))
print("  lam: first %.3g, last %.3g, clipped at 0 in %d of %d evaluations;  s at the end %.3g /s" % (state["lam"][0], state["lam"][-1], state["neg"], len(state["lam"]), fr(sol.t, yq)[i1]))
big = [j for j in range(N) if j != i1 and y0[j] > y0[:N].max() - 40]
for tt, yy in hist[:: max(1, len(hist) // 8)] + [hist[-1]]:
    print("     dt/t %.3g: chi %.5f  ln n %s" % ((tt - t0) / t0, yy[N + 1] / yy[N] ** 2, " ".join("%s %.3f" % (names[j], yy[j]) for j in range(N) if j != i1 and yy[j] > yy[:N].max() - 40)))
# check against the plain series over its own span: drift of the reduced system at the start vs measured
r0 = F0 + (-np.dot(grad, F0) / np.dot(grad, G)) * G
print("  start drifts reduced/measured: " + ", ".join("%s %.4f" % (names[j] if j < N else ("M" if j == N else "J"), r0[j] / meas[j]) for j in big + [N, N + 1] if meas[j] != 0))
