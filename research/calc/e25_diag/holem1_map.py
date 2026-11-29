"""Where and why the solve stops in piece -1 (BHs born between the 322 and 433 critical spins; 433 grows first).
Same questions as hole_map.py / hole_stage.py asked for piece 1 (2026-11-29).  Run from research/calc.
Reads out/work/hole_res.pkl (per-node results of the five Hoffman2 runs, written by hole_map.py) and the merged table.
"short" = usable range (tau_valid / 10) below 7.5e-3 eV yr, i.e. the table gives no valid value at 1e10 yr for mu = 0.75e-12 eV."""
import os, pickle, sys, warnings
from collections import Counter
import numpy as np
sys.path.insert(0, os.getcwd()); warnings.simplefilter("ignore")
import reftab8 as R8
P = -1
SHORT = 0.075                                   # tau_valid below this: not usable at tau = 7.5e-3
res = pickle.load(open("out/work/hole_res.pkl", "rb"))
z = np.load("out/reftab8.npz")
LT, ST, TV = z["LT_m1"], z["status_m1"], z["tau_valid_m1"]
A, LF, S = R8.A_NODES, R8.LF_NODES, R8.S_NODES[P]
pm = {k: v for k, v in res.items() if k[0] == P}
# the pickle must describe the merged table
bad = sum(1 for k, v in pm.items() if int(ST[k[1], k[2], k[3], k[4]]) != v["status"] or abs(float(TV[k[1], k[2], k[3], k[4]]) - v["tv"]) > 1e-6 * max(v["tv"], 1e-30))
print("piece -1: %d nodes in the result files, %d solved in the table; status/tau_valid differ from the table in %d nodes" % (len(pm), int((ST >= 0).sum()), bad))
print("sigma nodes %d (%.3g-%.3g): position of the natal spin, 0 = 433 critical spin, 1 = 322 critical spin" % (len(S), S[0], S[-1]))
short = lambda v: v["status"] == 1 and v["tv"] < SHORT   # noqa: E731
print("status: %s; short: %d" % (dict(Counter(v["status"] for v in pm.values())), sum(short(v) for v in pm.values())))
print("reasons of the status-1 nodes:", dict(Counter(v["reason"].split(":")[0][:40] for v in pm.values() if v["status"] == 1)))
print("reasons of the short nodes:   ", dict(Counter(v["reason"].split(":")[0][:40] for v in pm.values() if short(v))))
print("\n== 1. by alpha node: status 1 / all, short, reasons of the short ones, median log10 tau_valid of the short ones")
for ia in range(len(A)):
    ks = [k for k in pm if k[1] == ia]
    if not ks:
        continue
    st1 = [k for k in ks if pm[k]["status"] == 1]
    sh = [k for k in ks if short(pm[k])]
    print("  alpha %.3f: status 1 %4d / %d (%3.0f%%); short %4d (%3.0f%%) %s %s" % (A[ia], len(st1), len(ks), 100 * len(st1) / len(ks), len(sh), 100 * len(sh) / len(ks),
          dict(Counter(pm[k]["reason"].split(":")[0][:20] for k in sh)), ("median log10 range %.1f" % np.median([np.log10(max(pm[k]["tv"], 1e-12)) for k in sh])) if sh else ""))
print("\n== 2. share of short nodes by log10 f (rows) and alpha (columns); all sigma and M")
ias = [i for i in range(len(A)) if A[i] >= 0.2]
print("   lf    " + " ".join("a=%.3f" % A[i] for i in ias))
for kf in range(len(LF)):
    row = []
    for ia in ias:
        ks = [k for k in pm if k[1] == ia and k[3] == kf]
        row.append(sum(short(pm[k]) for k in ks) / max(len(ks), 1))
    if max(row) > 0:
        print("  %5.2f  " % LF[kf] + " ".join("  %3.0f%% " % (100 * x) for x in row))
sel = [k for k in pm if A[k[1]] >= 0.22 and LF[k[3]] <= 15.5]
print("\n== 3. by sigma, alpha >= 0.223 and lf <= 15.5 (%d nodes)" % len(sel))
for js in range(len(S)):
    ks = [k for k in sel if k[2] == js]
    sh = [k for k in ks if short(pm[k])]
    print("  sigma %.3f: short %3d / %d (%3.0f%%) %s" % (S[js], len(sh), len(ks), 100 * len(sh) / len(ks), ("median log10 range %.1f" % np.median([np.log10(max(pm[k]["tv"], 1e-12)) for k in sh])) if sh else ""))
print("\n== 4. M = 1 vs 300, same selection")
for il in (0, 1):
    ks = [k for k in sel if k[4] == il]; sh = [k for k in ks if short(pm[k])]
    print("  M node %d: short %d / %d (%.0f%%) %s" % (il, len(sh), len(ks), 100 * len(sh) / len(ks), dict(Counter(pm[k]["reason"].split(":")[0][:20] for k in sh))))
print("\n== 5. cost, same selection: calls (two runs), jumps, rejected BH steps, hours; cap of the run")
for nm, cond in (("short", short), ("not short", lambda v: not short(v))):
    vs = [pm[k] for k in sel if cond(pm[k])]
    nf = np.array([sum(v["nfev"]) for v in vs]); nj = np.array([sum(v["njump"]) for v in vs]); nb = np.array([sum(v["nbh"]) for v in vs]); hr = np.array([v["secs"] for v in vs]) / 3600
    print("  %s: n %d; calls median %.2g p90 %.2g; jumps median %d p90 %d; rejected BH steps median %d p90 %d (nodes with any: %d); hours median %.2f p90 %.2f sum %.0f; caps %s" % (
        nm, len(vs), np.median(nf), np.quantile(nf, 0.9), np.median(nj), np.quantile(nj, 0.9), np.median(nb), np.quantile(nb, 0.9), (nb > 0).sum(), np.median(hr), np.quantile(hr, 0.9), hr.sum(), dict(Counter(v["cap"] for v in vs))))
print("\n== 6. stage at the stop (short nodes, alpha >= 0.223): progress b at the end of the valid range (0 = natal spin, 1 = 433 critical spin, 2 = 544 critical spin)")
rows = []
for k in pm:
    v = pm[k]
    if not short(v) or A[k[1]] < 0.22:
        continue
    L = LT[k[1], k[2], k[3], k[4]].astype(float)
    tv = v["tv"]
    n = int(np.sum(np.isfinite(L) & (L <= np.log10(max(tv, 1e-300)))))
    b = float(R8.P8[max(n - 1, 0)])
    k1 = int(round(1.0 / (R8.P8[1] - R8.P8[0])))
    t433 = float(10 ** L[k1]) if np.isfinite(L[k1]) and L[k1] <= np.log10(max(tv, 1e-300)) else np.nan
    cs = R8.crit(np.array([A[k[1]]]))
    chi_end = float(np.ravel(R8.chi_of_w(R8.w_of_b(b, P, S[k[2]]), cs))[0])
    chi0 = float(np.ravel(R8.chi_of_w(P + S[k[2]], cs))[0])
    rows.append((A[k[1]], LF[k[3]], S[k[2]], k[4], tv, b, t433, chi0, chi_end, float(np.ravel(cs[2])[0]), float(np.ravel(cs[3])[0])))
r = np.array(rows)
b = r[:, 5]
print("short nodes: %d" % len(r))
for lo, hi, lab in ((-1, 0.005, "has not moved (b < 0.005; spin still at the natal value)"), (0.005, 0.5, "first half of the way to the 433 critical spin (0.005-0.5)"),
                    (0.5, 0.98, "second half (0.5-0.98)"), (0.98, 1.02, "at the 433 critical spin (0.98-1.02)"), (1.02, 1.98, "between the 433 and 544 critical spins (1.02-1.98)"), (1.98, 9, "at or below the 544 critical spin")):
    m = (b > lo) & (b <= hi)
    print("   %-62s %5d (%4.1f%%)" % (lab, m.sum(), 100 * m.mean()))
dchi = r[:, 7] - r[:, 8]
print("spin lost before the stop (natal - value at the stop): median %.4f, 90%% %.4f, max %.3f; room down to the 433 critical spin: median %.3f; to the 544 critical spin: median %.3f" % (
    np.median(dchi), np.quantile(dchi, 0.9), dchi.max(), np.median(r[:, 7] - r[:, 9]), np.median(r[:, 7] - r[:, 10])))
ok = np.isfinite(r[:, 6])
print("short nodes that had reached the 433 critical spin: %d of %d%s" % (ok.sum(), len(r), ("; stop/arrival median %.3g" % np.median(r[ok, 4] / r[ok, 6])) if ok.any() else ""))
print("by log10 f: n, share not moved, median b, median log10 tau_valid")
for lf in sorted(set(r[:, 1])):
    m = r[:, 1] == lf
    print("   lf %5.2f: n %4d; not moved %3.0f%%; median b %.3f; p90 b %.3f; median log10 range %.1f" % (lf, m.sum(), 100 * (b[m] <= 0.005).mean(), np.median(b[m]), np.quantile(b[m], 0.9), np.median(np.log10(np.maximum(r[m, 4], 1e-12)))))
print("by alpha: n, share not moved, median b, median log10 tau_valid")
for a in sorted(set(r[:, 0])):
    m = r[:, 0] == a
    print("   alpha %.3f: n %4d; not moved %3.0f%%; median b %.3f; p90 b %.3f; median log10 range %.1f" % (a, m.sum(), 100 * (b[m] <= 0.005).mean(), np.median(b[m]), np.quantile(b[m], 0.9), np.median(np.log10(np.maximum(r[m, 4], 1e-12)))))
np.save("out/work/holem1_rows.npy", r)
