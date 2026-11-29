"""Linear stability of the cloud at a stuck state: eigenvalues of the Jacobian of the right-hand side (finite differences),
in units of 1/t (t = age at the state).  Shows whether the state has fast, weakly damped or growing modes.
usage (research/calc): hole_eig.py <series npz> ..."""
import os, sys, warnings
import numpy as np
sys.path.insert(0, os.getcwd()); warnings.simplefilter("ignore")
import kinn, reftab8 as R8, sr
for fn in sys.argv[1:]:
    z = np.load(fn); t, y, names = z["t"], z["y"], [str(x) for x in z["names"]]
    p, ia, js, kf, il = (int(x) for x in z["key"]); a_, sig, f, M0, cs, chi0 = R8.node_params(p, ia, js, kf, il); mu = float(z["mu"])
    S = R8._system(len(names)); N = S.nl
    fr = kinn.make_rhs(S, M0, mu, f, gw=True)
    y0 = y[0].copy(); t0 = float(t[0])
    act = [i for i in range(N) if y0[i] > y0[:N].max() - 60] + [N, N + 1]          # populated levels and the BH
    J = np.zeros((len(act), len(act)))
    for c, j in enumerate(act):
        h = 1e-6 if j < N else 1e-9 * y0[j]
        yp, ym = y0.copy(), y0.copy(); yp[j] += h; ym[j] -= h
        J[:, c] = (fr(t0, yp)[act] - fr(t0, ym)[act]) / (2 * h)
    # scale the BH rows/columns to relative changes so that all variables are logarithmic
    sc = np.array([1.0 if j < N else y0[j] for j in act])
    Jl = J * sc[None, :] / sc[:, None]
    ev = np.linalg.eigvals(Jl) * t0
    ev = ev[np.argsort(-np.abs(ev))]
    f0 = fr(t0, y0)[act] / sc * t0
    print("=== %s alpha %.3f lf %.2f M %g tau %.3g; variables %s" % (os.path.basename(fn), a_, np.log10(f), M0, t0 * mu / sr.YR, [names[j] if j < N else ("M" if j == N else "J") for j in act]))
    print("   d ln y/d ln t at the state: " + " ".join("%+.3g" % x for x in f0))
    print("   eigenvalues x t (Re, Im): " + "  ".join("(%+.3g, %+.3g)" % (e.real, e.imag) for e in ev))
