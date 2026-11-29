"""Mechanism test for the stuck nodes.  For a plain-equation series that shows the 211 sawtooth:
(1) which processes make up d ln n_211/dt (they nearly cancel), and how sensitive the sum is to the big levels;
(2) sliding-mode prediction: keep 211 on the surface s(y) = d ln n_211/dt = 0 with a mean occupancy lam >= 0 chosen so that
    ds/dt = 0; predicted mean drifts F0 + lam G of the other levels and of the BH, against the drifts measured over whole
    periods of the series.   usage (research/calc): hole_mech.py <series npz> ..."""
import os, sys, warnings
import numpy as np
sys.path.insert(0, os.getcwd()); warnings.simplefilter("ignore")
import kinn, reftab8 as R8, sr, si
for fn in sys.argv[1:]:
    z = np.load(fn); t, y, names = z["t"], z["y"], [str(x) for x in z["names"]]
    p, ia, js, kf, il = (int(x) for x in z["key"]); a_, sig, f, M0, cs, chi0 = R8.node_params(p, ia, js, kf, il); mu = float(z["mu"])
    S = R8._system(len(names)); N = S.nl; i1 = names.index("211")
    fr = kinn.make_rhs(S, M0, mu, f, gw=True)
    v = y[:, i1]; d = np.diff(v)
    pk = np.flatnonzero((d[:-1] > 0) & (d[1:] <= 0)) + 1
    pk = np.array([k for k in pk if v[k] > v.max() - 5])
    keep = [pk[0]]
    for k in pk[1:]:
        if t[k] - t[keep[-1]] > 0.3 * np.median(np.diff(t[pk])) * 3: keep.append(k)
    pk = np.array(keep)
    per = np.diff(t[pk])
    print("=== %s: alpha %.3f lf %.2f M %g; tau %.4g; chi %.5f (critical spins 211/322: %.4f / %.4f); periods %d, period %.4g s = %.3g t" % (
        os.path.basename(fn), a_, np.log10(f), M0, t[0] * mu / sr.YR, y[0, N + 1] / y[0, N] ** 2, cs[0] if np.ndim(cs[0]) == 0 else np.ravel(cs[0])[0], np.ravel(cs[1])[0], len(per), np.median(per), np.median(per) / t[0]))
    k0, k1 = pk[1], pk[-1]
    ym = y[k0:k1 + 1].copy()
    w = np.gradient(t[k0:k1 + 1]); ybar = (ym * w[:, None]).sum(0) / w.sum()            # time average over whole periods
    meas = (y[k1] - y[k0]) / (t[k1] - t[k0])                                           # measured mean drifts
    lam_meas = (np.exp(ym[:, i1]) * w).sum() / w.sum()                                 # time-averaged n_211
    # (1) processes in d ln n_211/dt at the averaged state with 211 negligible
    y0 = ybar.copy(); y0[i1] = -100.0
    ln = y0[:N]; n = np.exp(ln); M = y0[N]; chi = y0[N + 1] / M ** 2; a = sr.alpha_of(1.0, mu) * M
    g = S.sr_rate(a, chi, S.levels); ci, ch = S.coef(a, chi); s4 = (si.MPL_GEV / f) ** 4; ct = (ci + ch) * s4; e = n / M ** 2; eq = (1.0 / sr.N0) / M ** 2
    mu_s = mu / sr.HBAR_EVS
    terms = [("superradiance of 211", mu_s * g[i1])]
    for q in range(len(S.I)):
        I, J, K = S.I[q], S.J[q], S.K[q]; val = 0.0
        if I == i1: val -= ct[q] * e[J] * (e[K] + eq)
        if J == i1: val -= ct[q] * e[I] * (e[K] + eq)
        if K == i1: val += ct[q] * e[I] * e[J]
        if val != 0: terms.append((S.names[q], mu_s * val))
    tot = sum(x[1] for x in terms)
    terms.sort(key=lambda x: -abs(x[1]))
    print("  d ln n_211/dt [1/s] at the mean state: total %.4g (from the right-hand side %.4g); largest terms:" % (tot, fr(t[k0], y0)[i1]))
    for nm, val in terms[:6]:
        print("      %-22s %+.6g" % (nm, val))
    # sensitivity of s to the other variables
    s0 = fr(t[k0], y0)[i1]
    grad = np.zeros(N + 2)
    for j in range(N + 2):
        if j == i1: continue
        h = 1e-6 if j < N else 1e-8 * y0[j]
        yp, ym_ = y0.copy(), y0.copy(); yp[j] += h; ym_[j] -= h
        grad[j] = (fr(t[k0], yp)[i1] - fr(t[k0], ym_)[i1]) / (2 * h)
    big = [j for j in range(N) if j != i1 and y0[j] > y0[:N].max() - 40]
    print("  sensitivity ds/d ln n [1/s]: " + ", ".join("%s %+.3g" % (names[j], grad[j]) for j in big) + "; ds/dchi %+.3g" % (grad[N + 1] * M ** 2))
    # (2) sliding mode
    F0 = fr(t[k0], y0)
    G = {}
    for L in (-45.0, -50.0):
        yl = y0.copy(); yl[i1] = L
        G[L] = (fr(t[k0], yl) - F0) / np.exp(L)
    lin = np.max(np.abs(G[-45.0] - G[-50.0])[[j for j in range(N + 2) if j != i1]] / (np.abs(G[-45.0])[[j for j in range(N + 2) if j != i1]] + 1e-300))
    Gv = G[-45.0]; Gv[i1] = 0.0; F0v = F0.copy(); F0v[i1] = 0.0
    lam = -np.dot(grad, F0v) / np.dot(grad, Gv)
    pred = F0v + lam * Gv
    print("  sliding mode: lam = mean n_211 = %.4g (ln %.2f); measured time average of n_211 %.4g (ln %.2f); G linear in n_211 to %.1e" % (lam, np.log(lam) if lam > 0 else np.nan, lam_meas, np.log(lam_meas), lin))
    print("  mean drifts [1/s]:            measured      predicted (F0 + lam G)    without 211 (F0)    ratio pred/meas")
    for j in big + [N, N + 1]:
        nm = names[j] if j < N else ("M" if j == N else "J")
        sc = 1.0 if j < N else 1.0 / y0[j]
        print("     %-4s %s  %+.5e    %+.5e          %+.5e       %.4f" % (nm, "d ln n/dt" if j < N else "d ln /dt ", meas[j] * sc, pred[j] * sc, F0v[j] * sc, pred[j] / meas[j] if meas[j] != 0 else np.nan))
    print("  time scales: 1/|d ln J/dt| = %.3g t;  e-fold times of the big levels in units of t: %s" % (1 / abs(meas[N + 1] / y0[N + 1]) / t[0], ", ".join("%s %.2g" % (names[j], 1 / abs(meas[j]) / t[0]) for j in big if meas[j] != 0)))
