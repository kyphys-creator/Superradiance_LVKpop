"""Piece -1: does the time to reach a given progress scale as 1/f^2 at small f (quasi-equilibrium), as it does in piece 1?
If so, the nodes that stop "before the spin has moved" at small f can be read against the solved nodes at larger f.
From the merged table: for alpha >= 0.223, every (alpha, sigma, M), the time tau_b at which progress b is first passed
(only where it lies inside the solved range tau_valid), as a function of log10 f.  Run from research/calc."""
import os, sys, warnings
import numpy as np
sys.path.insert(0, os.getcwd()); warnings.simplefilter("ignore")
import reftab8 as R8
z = np.load("out/reftab8.npz")
LT, ST, TV = z["LT_m1"].astype(float), z["status_m1"], z["tau_valid_m1"].astype(float)
A, LF, S = R8.A_NODES, R8.LF_NODES, R8.S_NODES[-1]
ia = np.flatnonzero(A >= 0.22)
dP = R8.P8[1] - R8.P8[0]
print("local slope d log10(tau_b) / d log10 f between neighbouring f nodes (both inside the solved range); alpha >= 0.223, all sigma, M")
for b in (0.01, 0.05, 0.1, 0.3, 0.5, 0.9, 1.0):
    k = int(round(b / dP))
    L = LT[ia][..., k]                                           # (alpha, sigma, f, M)
    ok = (ST[ia] >= 0) & np.isfinite(L) & (L <= np.log10(np.maximum(TV[ia], 1e-300)))
    sl = (L[:, :, 1:, :] - L[:, :, :-1, :]) / (LF[1:] - LF[:-1])[None, None, :, None]
    both = ok[:, :, 1:, :] & ok[:, :, :-1, :]
    print("  b = %.2f: nodes with tau_b inside the solved range: %d" % (b, ok.sum()))
    for lo, hi in ((8, 11), (11, 12.5), (12.5, 13.5), (13.5, 14.5), (14.5, 15.5), (15.5, 16.5), (16.5, 18), (18, 20.5)):
        m = both & ((LF[:-1] >= lo) & (LF[:-1] < hi))[None, None, :, None]
        if m.sum() >= 20:
            v = sl[m]
            print("     lf %4.1f-%4.1f: n %5d; slope median %+.2f (10%% %+.2f, 90%% %+.2f)" % (lo, hi, m.sum(), np.median(v), np.quantile(v, 0.1), np.quantile(v, 0.9)))
# how far down in f is the first movement (b = 0.01) solved, and what does 1/f^2 scaling predict below that?
k = int(round(0.01 / dP))
L = LT[ia][..., k]
ok = (ST[ia] >= 0) & np.isfinite(L) & (L <= np.log10(np.maximum(TV[ia], 1e-300)))
print("\nfirst movement (b = 0.01): lowest f node at which it is inside the solved range, per (alpha, sigma, M); and tau there")
first = np.where(ok.any(axis=2), np.argmax(ok, axis=2), -1)      # (alpha, sigma, M)
for j, i in enumerate(ia):
    f0 = first[j]; has = f0 >= 0
    lf0 = LF[f0[has]]; t0 = np.take_along_axis(L[j], f0[:, None, :], axis=1)[:, 0, :][has]
    print("  alpha %.3f: (sigma, M) columns with any %d of %d; lowest lf: median %.2f (min %.2f, max %.2f); log10 tau_b there: median %.1f (min %.1f, max %.1f)" % (
        A[i], has.sum(), has.size, np.median(lf0), lf0.min(), lf0.max(), np.median(t0), t0.min(), t0.max()))
# prediction for the nodes below: tau_0.01(lf) = tau_0.01(lf0) * 10^(2 (lf0 - lf)); compare with the solved range of the stopped nodes there
print("\nnodes that stop before b = 0.01 below the lowest solved f: is the stop consistent with 1/f^2 scaling (stop time < predicted first movement)?")
tot = cons = 0; marg = []
for j, i in enumerate(ia):
    for js in range(len(S)):
        for il in range(2):
            f0 = first[j, js, il]
            if f0 <= 0:
                continue
            tref = L[j, js, f0, il]
            for kf in range(f0):
                if ST[i, js, kf, il] != 1:
                    continue
                pred = tref + 2.0 * (LF[f0] - LF[kf])
                tot += 1; cons += np.log10(max(TV[i, js, kf, il], 1e-300)) < pred
                marg.append(pred - np.log10(max(TV[i, js, kf, il], 1e-300)))
marg = np.array(marg)
print("  stopped nodes below the lowest solved f: %d; stop earlier than the predicted first movement: %d (%.1f%%); log10(predicted / stop): median %.1f, 10%% %.1f, min %.1f" % (
    tot, cons, 100 * cons / max(tot, 1), np.median(marg), np.quantile(marg, 0.1), marg.min()))
print("  predicted first movement against the table limit tau = 0.13 (largest tau the table is used at): share of these nodes with predicted log10 tau_0.01 > log10(0.13): ", end="")
pm = []
for j, i in enumerate(ia):
    for js in range(len(S)):
        for il in range(2):
            f0 = first[j, js, il]
            if f0 <= 0: continue
            for kf in range(f0):
                if ST[i, js, kf, il] == 1:
                    pm.append((LF[kf], L[j, js, f0, il] + 2.0 * (LF[f0] - LF[kf])))
pm = np.array(pm)
print("%.1f%%" % (100 * (pm[:, 1] > np.log10(0.13)).mean()))
for lf in (9.0, 10.0, 11.0, 12.0, 12.5, 13.0, 13.5):
    m = np.abs(pm[:, 0] - lf) < 1e-9
    if m.any():
        print("     lf %.1f: n %4d; predicted log10 tau_0.01: median %.1f, min %.1f; above the table limit: %.0f%%" % (lf, m.sum(), np.median(pm[m, 1]), pm[m, 1].min(), 100 * (pm[m, 1] > np.log10(0.13)).mean()))
