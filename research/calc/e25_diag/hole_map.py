"""Where and why the solver stops in piece 1 (the range where the merged table is not valid).  Run from research/calc.
Reads the result files (reason, calls, jumps, rejected steps, time) and the merged table."""
import os, sys, warnings
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, os.getcwd())
warnings.simplefilter("ignore")
import reftab8 as R8
DIRS = ["out/work/h2_build8", "out/work/h2_cost8", "out/work/h2_buildm1", "out/work/h2_build10", "out/work/h2_resolve10"]
res = {}
for d in DIRS:
    for f in R8._result_files([d]):
        z = R8._read_npz(f)
        nbh = z.get("nbh", np.zeros_like(z["nfev"]))
        L = z.get("levels_node", np.full(len(z["key"]), 8, np.int8))
        for i, k in enumerate(z["key"]):
            res[tuple(int(x) for x in k)] = dict(status=int(z["status"][i]), tv=float(z["tau_valid"][i]), reason=str(z["reason"][i]), nfev=z["nfev"][i].tolist(),
                                                 njump=z["njump"][i].tolist(), nbh=nbh[i].tolist(), secs=float(z["secs"][i]), cap=int(z["cap"]), lev=int(L[i]), env=float(z["env"][i]))
A, LF, S1 = R8.A_NODES, R8.LF_NODES, R8.S_NODES[1]
p1 = {k: v for k, v in res.items() if k[0] == 1}
print("piece 1: %d nodes; sigma nodes %d (%.3g-%.3g); status 1: %d" % (len(p1), len(S1), S1[0], S1[-1], sum(v["status"] == 1 for v in p1.values())))
print("\n== 1. status-1 nodes in piece 1 by alpha node: count / all, by reason, share with range < 0.13 (= table limit TAU_MAX/10)")
for ia in range(len(A)):
    ks = [k for k in p1 if k[1] == ia]
    st1 = [k for k in ks if p1[k]["status"] == 1]
    if len(st1) < 20:
        continue
    rs = Counter(p1[k]["reason"] for k in st1)
    short = sum(p1[k]["tv"] < 0.13 for k in st1)
    print("  alpha %.3f (%d lev): %4d / %d (%.0f%%)  %s  range<0.13: %d  median log10 range %.1f" % (A[ia], p1[ks[0]]["lev"], len(st1), len(ks), 100 * len(st1) / len(ks), dict(rs), short, np.median([np.log10(max(p1[k]["tv"], 1e-12)) for k in st1])))
print("\n== 2. the band alpha 0.142-0.203: fraction of nodes with range < 0.13, by log10 f (rows) and alpha (columns); all sigma and M")
ias = [i for i in range(len(A)) if 0.14 <= A[i] <= 0.205]
print("   lf    " + "  ".join("a=%.3f" % A[i] for i in ias) + "    reasons in this row")
for kf in range(len(LF)):
    row, rs = [], Counter()
    for ia in ias:
        ks = [k for k in p1 if k[1] == ia and k[3] == kf]
        bad = [k for k in ks if p1[k]["status"] == 1 and p1[k]["tv"] < 0.13]
        rs.update(p1[k]["reason"] for k in bad)
        row.append(len(bad) / len(ks))
    if max(row) > 0:
        print("  %5.2f   " % LF[kf] + "  ".join("  %3.0f%% " % (100 * x) for x in row) + "   " + str(dict(rs)))
print("\n== 3. the same, by sigma (position of the natal spin between the 211 critical spin (0) and 0.995 (1)), alpha 0.155-0.186, lf 12.5-15.5")
sel = [k for k in p1 if 0.15 <= A[k[1]] <= 0.19 and 12.5 <= LF[k[3]] <= 15.5]
for js in range(len(S1)):
    ks = [k for k in sel if k[2] == js]
    bad = [k for k in ks if p1[k]["status"] == 1 and p1[k]["tv"] < 0.13]
    cs = R8.crit(np.array([0.17]))
    chi0 = float(np.asarray(R8.chi_of_w(1 + S1[js], cs)).ravel()[0])
    print("  sigma %.3f (chi0 ~ %.3f at alpha 0.17): %3d / %d (%.0f%%)  %s  median log10 range %s" % (S1[js], chi0, len(bad), len(ks), 100 * len(bad) / len(ks), dict(Counter(p1[k]["reason"] for k in bad)),
          ("%.1f" % np.median([np.log10(max(p1[k]["tv"], 1e-12)) for k in bad])) if bad else "-"))
print("\n== 4. M = 1 vs 300 in the same selection")
for il in (0, 1):
    ks = [k for k in sel if k[4] == il]; bad = [k for k in ks if p1[k]["status"] == 1 and p1[k]["tv"] < 0.13]
    print("  M node %d: %d / %d  %s" % (il, len(bad), len(ks), dict(Counter(p1[k]["reason"] for k in bad))))
print("\n== 5. cost in the selection: calls (sum of the two runs), jumps, rejected BH steps, hours, for bad vs good nodes")
for nm, cond in (("bad", lambda v: v["status"] == 1 and v["tv"] < 0.13), ("good", lambda v: not (v["status"] == 1 and v["tv"] < 0.13))):
    vs = [p1[k] for k in sel if cond(p1[k])]
    nf = np.array([sum(v["nfev"]) for v in vs]); nj = np.array([sum(v["njump"]) for v in vs]); nb = np.array([sum(v["nbh"]) for v in vs]); hr = np.array([v["secs"] for v in vs]) / 3600
    print("  %s: n %d; calls median %.2g p90 %.2g; jumps median %d p90 %d; rejected BH steps median %d p90 %d (nodes with any: %d); hours median %.2f p90 %.2f, sum %.0f" % (
        nm, len(vs), np.median(nf), np.quantile(nf, 0.9), np.median(nj), np.quantile(nj, 0.9), np.median(nb), np.quantile(nb, 0.9), (nb > 0).sum(), np.median(hr), np.quantile(hr, 0.9), hr.sum()))
print("\n== 6. where the solve stops, in units of tau = mu T [eV yr], bad nodes of the selection: histogram of log10 range by lf")
for lf in (12.5, 13.0, 13.5, 14.0, 14.5, 15.0, 15.5):
    bad = [p1[k] for k in sel if abs(LF[k[3]] - lf) < 1e-9 and p1[k]["status"] == 1 and p1[k]["tv"] < 0.13]
    if bad:
        t = np.log10([max(v["tv"], 1e-12) for v in bad])
        print("  lf %.1f: n %3d; log10 range: min %.1f, 10%% %.1f, median %.1f, 90%% %.1f, max %.1f; reasons %s" % (lf, len(bad), t.min(), np.quantile(t, 0.1), np.median(t), np.quantile(t, 0.9), t.max(), dict(Counter(v["reason"] for v in bad))))
import pickle
pickle.dump(res, open("out/work/hole_res.pkl", "wb"))
