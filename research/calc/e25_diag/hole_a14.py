"""Perturbativity (BGLS eq. A14, x = Gamma_k tau_X << 1) at the states where the solver is stuck, and along the series.
usage (research/calc): hole_a14.py <series npz> ..."""
import os, sys, warnings
from types import SimpleNamespace
import numpy as np
sys.path.insert(0, os.getcwd()); warnings.simplefilter("ignore")
import kinn, reftab8 as R8, sr, si
for fn in sys.argv[1:]:
    z = np.load(fn); t, y, names = z["t"], z["y"], [str(x) for x in z["names"]]
    p, ia, js, kf, il = (int(x) for x in z["key"]); a_, sig, f, M0, cs, chi0 = R8.node_params(p, ia, js, kf, il); mu = float(z["mu"])
    S = R8._system(len(names)); N = S.nl
    idx = np.unique(np.linspace(0, len(t) - 1, 400).astype(int))
    sol = SimpleNamespace(y=y[idx].T)
    x, arg = kinn.a14(S, sol, mu, f)
    k = int(np.argmax(x))
    # all processes at the state of the largest x
    yk = y[idx[k]]; n = np.exp(yk[:N]); M = yk[N]; chi = yk[N + 1] / M ** 2; a = sr.alpha_of(1.0, mu) * M
    ci, ch = S.coef(a, chi); s4 = (si.MPL_GEV / f) ** 4; e = n / M ** 2; tau = S.tau(a, chi)
    xs = a * (ci + ch) * s4 * e[S.I] * e[S.J] * tau
    order = np.argsort(-np.where(np.isfinite(xs), xs, -np.inf))[:5]
    rate = a * (ci + ch) * s4 * e[S.I] * e[S.J]                      # per-particle rate of the produced level, in 1/M
    print("=== %s: alpha %.3f lf %.2f M %g tau %.3g: x = Gamma_k tau_X along the series: median %.3g, max %.3g (%s)" % (
        os.path.basename(fn), a_, np.log10(f), M0, t[0] * mu / sr.YR, np.median(x), x[k], S.names[arg[k]]))
    for q in order:
        print("      %-20s x %.3g   (rate per particle %.3g /M = %.3g mu;  tau_X %.3g M;  levels ln n: %s %.1f, %s %.1f)" % (
            S.names[q], xs[q], rate[q], rate[q] / a, tau[q], names[S.I[q]], yk[S.I[q]], names[S.J[q]], yk[S.J[q]]))
    nt = int(np.sum(np.isfinite(tau)))
    print("      processes with a finite tau_X: %d of %d;  level spacing 322-211 ~ %.3g mu; largest per-particle rate of any process %.3g mu (%s)" % (
        nt, len(tau), abs(sr.omega_over_mu(a, 3, 2, 2, chi) - sr.omega_over_mu(a, 2, 1, 1, chi)), np.nanmax(rate) / a, S.names[int(np.nanargmax(rate))]))
