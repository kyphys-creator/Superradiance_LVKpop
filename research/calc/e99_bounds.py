"""E99: 印 5 の年齢で、(1) bounds の両端 と (2) 説明書がすすめる広い幅 [min(chi0, 0.85 x 544 の臨界スピン), chi0] が、直接解いた解を挟むか(2026-12-26)。

  ~/miniforge3/bin/python3 e99_bounds.py   -> out/e99_bounds.json
直接の解は E85 の照合の点(E98 と同じ 424 点、同じ 300 の年齢)。新しく解く履歴はない。
外に出る量は、直接の解を年齢 ±2% の内でずらしてもなお残る分(E98 と同じ決まり)。
"""
import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "share", "chi_sr8"))
import wmtab  # noqa: E402
from chi_sr8 import ChiSR8  # noqa: E402

OUT = os.path.join(HERE, "out", "work", "wm_offnode")
TAUS = np.logspace(-9, np.log10(0.13), 300)
TH = [1e-3, 0.01, 0.03, 0.1]


def main():
    m = ChiSR8(os.path.join(HERE, "..", "..", "share", "chi_sr8", "chi_sr8_tables.npz"))
    rec = []
    for name in ("A", "B", "C"):
        d = os.path.join(OUT, name)
        for j, (M, c0, a, f) in enumerate(np.load(os.path.join(d, "points.npy"))):
            r = wmtab.read_run(os.path.join(d, "pt%03d" % j))
            if r is None or not r["success"]:
                continue
            mu = a / (wmtab.GNEW * M)
            n = len(TAUS)
            lo, hi, reg = m.bounds(np.full(n, M), np.full(n, c0), TAUS / mu, np.full(n, mu), np.full(n, f))
            x = np.log(TAUS)
            lt = np.log(r["t"] * mu)
            ds = np.array([np.interp(x + s, lt, r["chi"], left=c0) for s in np.linspace(-0.02, 0.02, 9)])
            wlo = min(c0, 0.85 * float(m.chic(np.array([a]), 4)[0]))
            for k in np.flatnonzero(reg >= 3):
                o_b = max(lo[k] - ds[:, k].max(), ds[:, k].min() - hi[k], 0.0)
                o_w = max(wlo - ds[:, k].max(), ds[:, k].min() - c0, 0.0)
                rec.append((ord(name), j, a, np.log10(f), c0, TAUS[k], reg[k], lo[k], hi[k], o_b, o_w, wlo, ds[4, k]))
    R = np.array(rec)
    out = {}
    for lab, sel in (("flag5", R[:, 6] == 5), ("flag3", R[:, 6] == 3)):
        S = R[sel]
        if not len(S):
            out[lab] = dict(n=0)
            continue
        o = dict(n=int(len(S)), points=len({(a, b) for a, b in S[:, :2]}))
        for key, col in (("bounds", 9), ("wide", 10)):
            v = S[:, col]
            o[key] = dict(max_outside=float(v.max()), **{"ages_outside_gt_%g" % t: int((v > t).sum()) for t in TH}, **{"points_outside_gt_%g" % t: len({(a, b) for a, b in S[v > t][:, :2]}) for t in TH})
        below = S[:, 7] - S[:, 12] > 1e-3
        above = S[:, 12] - S[:, 8] > 1e-3
        o["direct_below_lo_ages"] = int(below.sum())
        o["direct_above_hi_ages"] = int(above.sum())
        out[lab] = o
    S = R[(R[:, 6] == 5) & (R[:, 9] > 1e-3)]
    pts = collections.defaultdict(list)
    for s in S:
        pts[(chr(int(s[0])), int(s[1]))].append(s)
    out["flag5_points_outside_bounds"] = [dict(set=k[0], j=k[1], alpha=float(v[0][2]), log10f=float(v[0][3]), chi0=float(v[0][4]), ages=len(v), max_outside=float(max(s[9] for s in v)),
                                               side="below" if v[int(np.argmax([s[9] for s in v]))][12] < v[int(np.argmax([s[9] for s in v]))][7] else "above",
                                               tau=[float(min(s[5] for s in v)), float(max(s[5] for s in v))]) for k, v in sorted(pts.items(), key=lambda kv: -max(s[9] for s in kv[1]))]
    json.dump(out, open(os.path.join(HERE, "out", "e99_bounds.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
