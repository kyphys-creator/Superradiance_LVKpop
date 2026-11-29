"""Further checks of the merged table.  Run from research/calc.
(a) nodes whose spin rises above the natal spin (the conservation break of the old solver), new vs old table, per piece
(b) the 38 nodes where resolve10 is shorter than build10: do the two solutions agree in the common range?
(c) valid range per piece: how much of the table is usable to tau = TAU_MAX / 10, new vs old"""
import os, sys, warnings
from collections import Counter
import numpy as np
sys.path.insert(0, os.getcwd())
warnings.simplefilter("ignore")
import reftab8 as R8
import e25_fixcheck as FC
zn = {k: v for k, v in np.load("out/reftab8.npz").items()}
zo = {k: v for k, v in np.load("out/work/reftab8_v1_20261120.npz").items()}
want = R8.all_nodes()
print("== (a) nodes with chi rising above chi0 by more than 1e-3 (and the largest rise)")
for nm, z in (("new", zn), ("old", zo)):
    out = {}
    for p in R8.PIECES:
        tg = R8.PIECE_TAG[p]; n = 0; mx = 0.0; reb = 0
        for k in want:
            if k[0] != p:
                continue
            a, sig, f, M, cs, chi0 = R8.node_params(*k)
            s = FC.spin_up(dict(LT=z[f"LT_{tg}"][k[1:]], RZ=z[f"RZ_{tg}"][k[1:]]), p, sig, cs)
            if s > 1e-3:
                n += 1; mx = max(mx, s)
                reb += (p == -1 and a >= 0.18 and R8.LF_NODES[k[3]] <= 14.5)
        out[p] = (n, round(mx, 3), reb)
    print("  %s: %s   (count, largest rise, of which inside the piece -1 rebuild range)" % (nm, out))

print("== (b) resolve10 shorter than build10: agreement in the common range (time shift 2% allowed)")
b10, r10 = {}, {}
for d, dd in (("out/work/h2_build10", b10), ("out/work/h2_resolve10", r10)):
    for f in R8._result_files([d]):
        dd.update(R8._unpack(f))
sh = [k for k in r10 if k in b10 and r10[k]["tau_valid"] < b10[k]["tau_valid"]]
rows = []
for k in sh:
    p = k[0]; a, sig, f, M, cs, chi0 = R8.node_params(*k)
    lim = np.log10(r10[k]["tau_valid"] / 10.0)
    lq = np.arange(-6.0, lim + 1e-9, 0.005)
    if len(lq) < 2:
        rows.append((k, None)); continue
    cn, co = FC.chi_curve(r10[k], p, sig, cs, lq), FC.chi_curve(b10[k], p, sig, cs, lq)
    s_ = int(round(np.log10(1.02) / 0.005)) + 1
    dd = np.full(len(lq), np.inf)
    for s in range(-s_, s_ + 1):
        x = np.roll(co, s)
        if s > 0: x[:s] = co[0]
        if s < 0: x[s:] = co[-1]
        dd = np.minimum(dd, np.abs(cn - x))
    rows.append((k, float(dd.max())))
d = np.array([r[1] for r in rows if r[1] is not None])
print("  nodes %d; common range too short to compare (< 1e-5): %d; max |dchi| in the common range: median %.2g, max %.2g; > 0.03: %d"
      % (len(sh), sum(r[1] is None for r in rows), np.median(d), d.max(), (d > 0.03).sum()))
lost = np.array([np.log10(b10[k]["tau_valid"] / r10[k]["tau_valid"]) for k in sh])
print("  range lost (decades of tau): median %.2f, max %.2f; nodes losing > 0.3 decade: %d" % (np.median(lost), lost.max(), (lost > 0.3).sum()))

print("== (c) fraction of nodes usable to tau >= 0.13 (mu T for mu 1e-11 eV... in table units) and by decade, new | old")
TM = float(R8.TAU_MAX)
print("  TAU_MAX = %.3g" % TM)
for p in R8.PIECES:
    tg = R8.PIECE_TAG[p]
    for nm, z in (("new", zn), ("old", zo)):
        st, tv = z[f"status_{tg}"], z[f"tau_valid_{tg}"]
        m = st >= 0
        full = (st[m] == 0).mean()
        t = np.where(st[m] == 0, TM, tv[m])
        print("  piece %2d %s: full %.4f; range >= TAU_MAX/10: %.4f; >= 1e-2: %.4f; >= 1e-3: %.4f; < 1e-5: %d nodes" % (p, nm, full, (t >= TM / 10).mean(), (t >= 1e-2).mean(), (t >= 1e-3).mean(), (t < 1e-5).sum()))
