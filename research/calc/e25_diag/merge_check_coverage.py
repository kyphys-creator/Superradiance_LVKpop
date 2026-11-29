"""Where does the merged table return 'not valid' because of the flagged short nodes?  New vs old table.  Run from research/calc."""
import json, os, sys, warnings
import numpy as np
sys.path.insert(0, os.getcwd())
warnings.simplefilter("ignore")
import reftab8 as R8
import sr
tabs = {"new": R8.load_table("out/reftab8.npz"), "old": R8.load_table("out/work/reftab8_v1_20261120.npz")}
rng = np.random.default_rng(28)
def valid(tab, T, M, chi0, mu, lf):
    a = mu * sr.alpha_of(M, 1.0)
    c, v, pc, sp, blk = R8.lookup8(tab, T, a, chi0, 10.0 ** lf, M, mu)
    return v, pc, a
print("== 1. random sample: M log-uniform 5-100 Msun, chi0 uniform 0-0.99, mu log-uniform 0.2-2e-12 eV, log10 f uniform 9-20.5, age log-uniform 1e6-1.4e10 yr")
n = 2000000
M = np.exp(rng.uniform(np.log(5), np.log(100), n)); chi0 = rng.uniform(0, 0.99, n); mu = np.exp(rng.uniform(np.log(0.2e-12), np.log(2e-12), n))
lf = rng.uniform(9, 20.5, n); T = np.exp(rng.uniform(np.log(1e6), np.log(1.4e10), n))
k = (mu * sr.alpha_of(M, 1.0) >= 0.008) & (mu * sr.alpha_of(M, 1.0) <= 0.5)      # the table's alpha range
M, chi0, mu, lf, T = M[k], chi0[k], mu[k], lf[k], T[k]
print('  kept %d of %d (alpha inside 0.008-0.5)' % (k.sum(), n))
res = {}
for nm, tab in tabs.items():
    v, pc, a = valid(tab, T, M, chi0, mu, lf)
    res[nm] = v
    inband = (a >= 0.142) & (a <= 0.203) & (pc == 1)
    print("  %s: valid %.4f overall; piece 1 %.4f; piece 1 with alpha 0.142-0.203 %.4f (this cell holds %.2f%% of the sample)" % (nm, v.mean(), v[pc == 1].mean(), v[inband].mean(), 100 * inband.mean()))
lost = res["old"] & ~res["new"]; gain = res["new"] & ~res["old"]
print("  valid in old but not in new: %.4f%% of the sample; valid in new but not in old: %.4f%%" % (100 * lost.mean(), 100 * gain.mean()))
print("  the lost points: alpha %.3f-%.3f (5-95%%: %.3f-%.3f), log10 f %.1f-%.1f (5-95%%: %.1f-%.1f), piece %s" % (a[lost].min(), a[lost].max(), *np.quantile(a[lost], [0.05, 0.95]), lf[lost].min(), lf[lost].max(), *np.quantile(lf[lost], [0.05, 0.95]), dict(zip(*np.unique(pc[lost], return_counts=True)))))
print("  the gained points: alpha 5-95%%: %.3f-%.3f, log10 f 5-95%%: %.1f-%.1f, piece %s" % (*np.quantile(a[gain], [0.05, 0.95]), *np.quantile(lf[gain], [0.05, 0.95]), dict(zip(*np.unique(pc[gain], return_counts=True)))))

print("== 2. mu = 0.75e-12 eV, chi0 = 0.7 and 0.9: largest age (yr) up to which the table is valid, per mass and log10 f   (new | old; 'all' = to 1.4e10 yr)")
t = np.geomspace(1e5, 1.4e10, 600)
def reach(tab, M, chi0, mu, lf):
    v, pc, a = valid(tab, t, np.full(len(t), M), np.full(len(t), chi0), np.full(len(t), mu), np.full(len(t), lf))
    bad = np.flatnonzero(~v)
    return None if len(bad) == 0 else (t[bad[0] - 1] if bad[0] > 0 else 0.0)
fmt = lambda x: " all  " if x is None else ("%.0e" % x if x > 0 else " none ")
out = {}
for mu in (0.75e-12, 0.40e-12):
    for chi0 in (0.7, 0.9):
        print("  mu %.2fe-12 eV, chi0 %.1f" % (mu / 1e-12, chi0))
        Ms = (25.0, 27.5, 30.0, 32.5, 35.0) if mu > 0.5e-12 else (45.0, 50.0, 55.0, 60.0, 65.0)
        print("     log10 f " + "".join("  M=%-12.1f" % M for M in Ms) + "   (alpha " + ", ".join("%.3f" % float(mu * sr.alpha_of(M, 1.0)) for M in Ms) + ")")
        for lfv in (9.0, 10.0, 11.0, 12.0, 12.5, 13.0, 13.5, 14.0, 14.5, 15.0, 15.5, 16.0, 17.0, 18.0, 20.0):
            row = []
            for M in Ms:
                rn, ro = reach(tabs["new"], M, chi0, mu, lfv), reach(tabs["old"], M, chi0, mu, lfv)
                row.append("%s|%s" % (fmt(rn), fmt(ro)))
                out["%g|%g|%g|%g" % (mu, chi0, M, lfv)] = (rn, ro)
            print("     %5.1f   " % lfv + "  ".join(row))
json.dump(out, open("out/e25_merge_check_coverage.json", "w"), indent=1)
