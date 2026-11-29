"""At which stage of the spin-down does the solve stop?  For every piece-1 node of the merged table that stops before the
table limit (tau < 0.13), read the spin at the end of its valid range from the table and place it between the critical
spins: w = 2 at chi 0.995, 1 at the 211 critical spin, 0 at the 322 critical spin.  Run from research/calc."""
import os, sys, warnings
from collections import Counter
import numpy as np
sys.path.insert(0, os.getcwd()); warnings.simplefilter("ignore")
import reftab8 as R8
z = np.load("out/reftab8.npz")
LT, ST, TV = z["LT_p1"], z["status_p1"], z["tau_valid_p1"]
A, LF, S1 = R8.A_NODES, R8.LF_NODES, R8.S_NODES[1]
rows = []
for ia in range(len(A)):
    if not (0.14 <= A[ia] <= 0.19):
        continue
    cs = R8.crit(np.array([A[ia]]))
    for js in range(len(S1)):
        for kf in range(len(LF)):
            for il in range(2):
                if ST[ia, js, kf, il] != 1 or TV[ia, js, kf, il] >= 0.13:
                    continue
                tv = float(TV[ia, js, kf, il]); L = LT[ia, js, kf, il]
                b = R8.P8[max(int(np.sum(L <= np.log10(tv))) - 1, 0)]           # progress reached at the end of the valid range
                w = float(np.ravel(R8.w_of_b(b, 1, S1[js]))[0])
                # time at which the 211 critical spin (w = 1) was reached: b such that w_of_b = 1
                bb = R8.P8; ww = np.ravel(R8.w_of_b(bb, 1, S1[js]))
                k1 = np.flatnonzero(ww <= 1.0 + 1e-9)
                t211 = float(10 ** L[k1[0]]) if len(k1) and np.isfinite(L[k1[0]]) else np.nan
                rows.append((A[ia], LF[kf], S1[js], il, tv, w, t211))
r = np.array(rows)
print("nodes that stop before tau 0.13, alpha 0.142-0.186: %d" % len(r))
w = r[:, 5]
print("position at the stop (w: 1 = 211 critical, 0 = 322 critical):")
for lo, hi, lab in ((1.02, 9, "still above the 211 critical spin (w > 1.02)"), (0.98, 1.02, "at the 211 critical spin (0.98-1.02)"), (0.5, 0.98, "between, upper half (0.5-0.98)"), (0.02, 0.5, "between, lower half (0.02-0.5)"), (-9, 0.02, "at or below the 322 critical spin")):
    m = (w > lo) & (w <= hi)
    print("   %-48s %5d (%.0f%%)" % (lab, m.sum(), 100 * m.mean()))
ok = np.isfinite(r[:, 6])
ratio = r[ok, 4] / r[ok, 6]
print("nodes that had reached the 211 critical spin before stopping: %d of %d; (stop time)/(arrival time at the 211 critical spin): median %.3g, 10%% %.3g, 90%% %.3g" % (ok.sum(), len(r), np.median(ratio), np.quantile(ratio, 0.1), np.quantile(ratio, 0.9)))
print("by log10 f: share at/below the 211 critical spin at the stop, median w, median stop/arrival")
for lf in sorted(set(r[:, 1])):
    m = r[:, 1] == lf
    mm = m & ok
    print("   lf %5.2f: n %4d; w <= 1.02: %3.0f%%; median w %.2f; stop/arrival median %s" % (lf, m.sum(), 100 * (w[m] <= 1.02).mean(), np.median(w[m]), ("%.3g" % np.median(r[mm, 4] / r[mm, 6])) if mm.any() else "-"))
