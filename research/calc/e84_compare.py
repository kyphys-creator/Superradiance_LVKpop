"""E84: 上限を細かくした見本の解き直し(out/work/wmchk_tight, wmchk_tighter)と、表の値の比べ。

物差しは履歴全体での |Delta chi| の最大(tau <= 1.3、両方が有効な範囲)。
実行(research/calc から): ~/miniforge3/bin/python3 e84_compare.py
"""
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reftab8 as R  # noqa: E402
import e83_scaling as S  # noqa: E402

TAB = "out/work/reftab8_wm_20261212.npz"


def load(d):
    out = {}
    for f in sorted(glob.glob("out/work/%s/build8_0*.npz" % d)):
        z = np.load(f, allow_pickle=True)
        for i, k in enumerate(z["key"]):
            out[tuple(int(x) for x in k)] = dict(LT=z["LT"][i], RZ=z["RZ"][i], status=int(z["status"][i]),
                                                 tv=float(z["tau_valid"][i]), secs=float(z["secs"][i]),
                                                 reason=str(z["reason"][i]))
    return out


def hist(rec, key):
    p, ia, j, k, il = key
    _, sig, _, _, cs, _ = R.node_params(p, ia, j, k, il)
    return S.chi_of(S.b_of(rec["LT"], rec["RZ"], S.LQ), p, sig, cs)


def tabrec(z, key):
    p, ia, j, k, il = key
    t = S.TAGS[p]
    return dict(LT=z["LT_" + t][ia, j, k, il], RZ=z["RZ_" + t][ia, j, k, il], status=int(z["status_" + t][ia, j, k, il]),
                tv=float(z["tau_valid_" + t][ia, j, k, il]))


def group(key):
    p, _, _, k, _ = key
    return {0: "p0", -1: "p-1"}.get(p, "p1 logf>=13.5" if k >= 22 else "p1 logf<=13.25")


def dmax(a, b, key):
    m = S.LQ <= np.log10(min(a["tv"], b["tv"], 1.3)) + 1e-9
    return float(np.abs(hist(a, key) - hist(b, key))[m].max())


def main():
    z = np.load(TAB)
    t1, t2 = load("wmchk_tight"), load("wmchk_tighter")
    for name, t in (("tight", t1), ("tighter", t2)):
        n = len(np.load("out/work/wmchk_%s/build8_nodes.npy" % name))
        ok = [k for k, r in t.items() if r["status"] == 0]
        print("%s: listed %d, returned %d, solved %d, not solved %s" % (
            name, n, len(t), len(ok), [(k, r["reason"]) for k, r in t.items() if r["status"] != 0]))
    print("\n== tight vs table ==")
    rows = []
    for k, r in sorted(t1.items()):
        if r["status"] != 0:
            continue
        tr = tabrec(z, k)
        if tr["status"] != 0:
            continue
        d = dmax(r, tr, k)
        rows.append((group(k), k, d, r["secs"]))
        print("%-16s %-22s %.5f  %7.0f s" % (group(k), k, d, r["secs"]))
    print()
    for g in sorted({r[0] for r in rows}):
        d = np.array([r[2] for r in rows if r[0] == g])
        print("%-16s n=%2d  >0.005: %2d  >0.01: %2d  >0.02: %2d  median %.5f  max %.5f" % (
            g, len(d), (d > 0.005).sum(), (d > 0.01).sum(), (d > 0.02).sum(), np.median(d), d.max()))
    print("\n== tighter vs tight ==")
    for k in sorted(set(t1) & set(t2)):
        if t1[k]["status"] == 0 and t2[k]["status"] == 0:
            print("%-22s %.2e   secs %7.0f -> %7.0f" % (k, dmax(t1[k], t2[k], k), t1[k]["secs"], t2[k]["secs"]))


if __name__ == "__main__":
    main()
