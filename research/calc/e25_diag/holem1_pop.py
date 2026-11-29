"""How much of a population falls where the new table (out/reftab8.npz) gives no valid value (2026-11-29).
Population as in E15 / E17: mass uniform in 8-80 Msun (reported by mass bin), natal spin Beta(0.69, 2.28) (also Beta(2, 5) and
uniform 0-0.99), ages from the first-generation age model (share/ages, default) and fixed 6 Gyr.
For each (mu, f): share of samples that are not valid, by piece of the natal spin (1: above the 211 critical spin, 0: between
211 and 322, -1: between 322 and 433, -2: between 433 and 544), the width of the bracket [lower end, upper end] of the
not-valid samples, and for comparison the flags of the standalone version (three levels, share/chi_sr).
Run from research/calc: python3 e25_diag/holem1_pop.py [n]   -> out/e25_holem1_pop.json"""
import json, os, sys, time, warnings
import numpy as np
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), "..", "..", "share", "chi_sr")); sys.path.insert(0, os.path.join(os.getcwd(), "..", "..", "share", "ages"))
warnings.simplefilter("ignore")
import ages, chi_sr, e27_newtable as N, reftab8 as R8
n = int(float(sys.argv[1])) if len(sys.argv) > 1 else 100000
rng = np.random.default_rng(1129)
new = N.NewTable()
old = chi_sr.ChiSR(os.path.join(os.getcwd(), "..", "..", "share", "chi_sr", "chi_sr_tables.npz"))
M = rng.uniform(8.0, 80.0, n)
SPINS = {"Beta(0.69,2.28)": np.minimum(rng.beta(0.69, 2.28, n), 0.99), "Beta(2,5)": np.minimum(rng.beta(2.0, 5.0, n), 0.99), "uniform": rng.uniform(0.0, 0.99, n)}
tn = ages.AgeModel().nodes(1, 0.2, 400)                       # first generation, default model, merger redshift 0.2 (as in E27)
AGES = {"age model": rng.choice(tn, n), "6 Gyr": np.full(n, 6e9)}
BINS = [(8, 20), (20, 40), (40, 60), (60, 80)]
out = {"n": n, "age_model_median_yr": float(np.median(tn)), "cases": {}}
t0 = time.time()
for mu in (0.40e-12, 0.71e-12, 0.89e-12):
    a = new.alpha(M, np.full(n, mu))
    cs = R8.crit(np.clip(a, 0.003, 0.52))
    for sn, c0 in SPINS.items():
        pp = np.asarray(R8.piece_of(np.asarray(R8.w_of_chi(c0, cs), float))).astype(int)
        pp = np.where(a > 0.5, 9, pp)                        # 9: alpha above the table
        for an, T in AGES.items():
            for lf in (12.0, 12.5, 13.0, 14.0, 15.0, 16.0, 17.0, 19.0):
                c, r = new(M, c0, T, mu, 10.0 ** lf)
                bad = r == 3
                # split the not-valid samples: "no node" (a corner node was never solved: alpha below the first node of pieces -1 / -2,
                # where the cloud does not grow within any age and the table means chi0; or alpha above the table) and "partial"
                # (a corner node was solved only part of the way: the real gap)
                lim = np.zeros(n)
                q = np.flatnonzero((a >= R8.A_NODES[0]) & (a <= R8.A_NODES[-1]))
                lim[q] = new.tau_limit(a[q], c0[q], np.full(len(q), 10.0 ** lf), M[q])[0]
                part = bad & (lim > 0)
                nonode = bad & ~part
                low = np.minimum(c0, np.where(a <= 0.5, new.low_end(np.minimum(a, 0.5)), c0))
                width = np.where(bad, c - low, 0.0)           # bracket of the not-valid samples (upper end - lower end)
                co, ro = old(M, c0, T, mu, 10.0 ** lf)
                d = {"not_valid": round(float(bad.mean()), 4), "partial": round(float(part.mean()), 4), "no_node": round(float(nonode.mean()), 4),
                     "partial_width_gt_0.05": round(float((part & (width > 0.05)).mean()), 4),
                     "partial_upper_end_is_natal": round(float((part & (np.abs(c - c0) < 1e-6)).mean()), 4),
                     "width_median_of_partial": round(float(np.median(width[part])), 3) if part.any() else None,
                     # per piece: [share of the population, partial, no node]
                     "by_piece": {str(p): [round(float((pp == p).mean()), 4), round(float((part & (pp == p)).mean()), 4), round(float((nonode & (pp == p)).mean()), 4)]
                                  for p in (1, 0, -1, -2, -9, 9)},
                     # per mass bin (shares within the bin): [partial, partial in piece 1, partial in piece -1, no node]
                     "by_mass": {"%d-%d" % b: [round(float(x[(M >= b[0]) & (M < b[1])].mean()), 4) for x in (part, part & (pp == 1), part & (pp == -1), nonode)] for b in BINS},
                     "standalone_flags": {str(k): round(float((ro == k).mean()), 4) for k in sorted(set(int(x) for x in np.unique(ro)))},
                     "standalone_flag3_by_mass": {"%d-%d" % b: round(float((ro == 3)[(M >= b[0]) & (M < b[1])].mean()), 4) for b in BINS},
                     "standalone_flag345_by_mass": {"%d-%d" % b: round(float((ro >= 3)[(M >= b[0]) & (M < b[1])].mean()), 4) for b in BINS}}
                out["cases"]["mu%.2e|%s|%s|lf%.1f" % (mu, sn, an, lf)] = d
        print("mu %.2e %s done, %.0f s" % (mu, sn, time.time() - t0), flush=True)
json.dump(out, open("out/e25_holem1_pop.json", "w"), indent=0)
print("done %.0f s" % (time.time() - t0))
