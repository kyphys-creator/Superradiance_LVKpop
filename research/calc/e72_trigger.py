"""E72: alpha=0.418 の節で、1.09e12 年に雲が崩れ始める理由(2026-12-07、ユーザー「崩れ始めた理由を調べる」)。

読むもの(git に入れない):
  out/work/wm_qss_track : E67 の実行。止まる前の準位の動き。
  out/work/wm_955_rate/s0,s1,s2,s4,s5 : E67 の実行の行の状態を、時計を 100 年に書き換えてふつうの解法に渡し、
        9-5-5 だけ ln N = -120 に置いた短い実行。初めの行の傾きが 9-5-5 の正味の率。
  out/work/wm_955_rate/va..vf : s5(または s4)の状態で、スピンだけを替えたもの。
出力は out/e72.json。実行: research/calc から `python3 e72_trigger.py`。公開コードの値は写さない。
"""
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out")
from e58_avg_trial import read_wm  # noqa: E402

NODE = "p0_a44_s13_f8_m1"
W = os.path.join("out", "work")
Q = (9, 5, 5)
WATCH = [(5, 2, 2), (5, 3, 3), (4, 3, 3), (4, 2, 2), (6, 3, 3), (3, 2, 2), (6, 2, 2), (9, 8, 8), (5, 4, 4), (7, 4, 4), (7, 3, 3), (7, 6, 6), (7, 5, 5), (7, 2, 2), (9, 5, 5)]


def lab(q):
    return "-".join(map(str, q))


def main():
    res = {}
    # --- the track before the stop
    t, S, chi, M, modes = read_wm(os.path.join(HERE, W, "wm_qss_track", NODE))
    L = np.log(np.maximum(S, 1e-300))
    mm = [tuple(x[:3]) for x in modes]
    i9 = mm.index(Q)
    tend = float(t[-1])
    floor = float(L[i9].min())
    k0 = int(np.where(L[i9] > floor + 0.03)[0][0])
    back = [1.0e12, 5.0e11, 1.9e11, 2.6e10, 4.8e9, 8.7e3, 7.1e2, 43.0, 5.6, 0.54, 0.0]
    idx = sorted(set(max(1, min(len(t) - 1, int(np.searchsorted(t, tend - b)))) for b in back))
    res["track"] = dict(t_end_yr=tend, floor_lnN=floor, first_row_above_floor=dict(before_end_yr=tend - float(t[k0]), lnN=float(L[i9, k0]), spin=float(chi[k0]), step_yr=float(t[k0] - t[k0 - 1])),
                        before_end_yr=[tend - float(t[k]) for k in idx], spin=[float(chi[k]) for k in idx], mass=[float(M[k]) for k in idx],
                        lnN={lab(q): [float(L[mm.index(q), k]) for k in idx] for q in WATCH},
                        rate_955_per_yr=[float((L[i9, k] - L[i9, k - 1]) / (t[k] - t[k - 1])) for k in range(k0, len(t))],
                        rate_955_before_end_yr=[tend - float(t[k]) for k in range(k0, len(t))])
    # largest change of the populated levels over the last 1e12 yr before 9-5-5 leaves the floor
    ka = idx[0]
    kb = k0 - 1
    pop = [i for i in range(len(mm)) if L[i, kb] > -60.0]
    res["track"]["drift_populated"] = sorted([dict(level=lab(mm[i]), lnN_a=float(L[i, ka]), lnN_b=float(L[i, kb]), d=float(L[i, kb] - L[i, ka])) for i in pop], key=lambda x: x["d"])
    res["track"]["drift_span_yr"] = float(t[kb] - t[ka])
    print("track:", json.dumps({k: v for k, v in res["track"].items() if k not in ("lnN", "rate_955_per_yr", "rate_955_before_end_yr")}, ensure_ascii=False))

    # --- net rate of 9-5-5 in the short runs
    src = open(os.path.join(HERE, W, "wm_955_rate", "mkrestart3.py.txt")).read()
    runs = {}
    for nm in ("s0", "s1", "s2", "s4", "s5", "va", "vb", "vc", "vd", "ve", "vf"):
        d = os.path.join(W, "wm_955_rate", nm, NODE)
        tt, SS, cc, MM, md = read_wm(os.path.join(HERE, d))
        LL = np.log(np.maximum(SS, 1e-300))
        m2 = [tuple(x[:3]) for x in md]
        i = m2.index(Q)
        r = np.diff(LL[i, 1:8]) / np.diff(tt[1:8])
        runs[nm] = dict(dir=d, spin=float(cc[1]), mass=float(MM[1]), lnN_955_start=float(LL[i, 1]), rate_first_per_yr=float(r[0]), rate_first6_per_yr=[float(x) for x in r], first_step_yr=float(tt[2] - tt[1]),
                        lnN_622=float(LL[m2.index((6, 2, 2)), 1]), lnN_722=float(LL[m2.index((7, 2, 2)), 1]), lnN_733=float(LL[m2.index((7, 3, 3)), 1]), lnN_744=float(LL[m2.index((7, 4, 4)), 1]))
        print(nm, json.dumps(runs[nm], ensure_ascii=False))
    # which row of the track each s-run came from: match by spin
    for nm in ("s0", "s1", "s2", "s4", "s5"):
        k = int(np.argmin(np.abs(chi - runs[nm]["spin"])))
        runs[nm]["before_end_yr"] = tend - float(t[k])
    res["runs"] = runs
    # the same state, other spin: zero of the rate (first value) by linear interpolation between vb and vc
    a, b = runs["vb"], runs["vc"]
    res["spin_zero_fixed_state"] = a["spin"] - a["rate_first_per_yr"] * (b["spin"] - a["spin"]) / (b["rate_first_per_yr"] - a["rate_first_per_yr"])
    res["drate_dspin_fixed_state"] = (b["rate_first_per_yr"] - runs["vf"]["rate_first_per_yr"]) / (b["spin"] - runs["vf"]["spin"])
    # along the track: slope of the rate in time between s2 and s4, time to the zero, growth from the floor
    s2, s4, s5 = runs["s2"], runs["s4"], runs["s5"]
    g = (s4["rate_first_per_yr"] - s2["rate_first_per_yr"]) / (s2["before_end_yr"] - s4["before_end_yr"])
    efolds = res["track"]["first_row_above_floor"]["lnN"] - floor
    tau = math.sqrt(2.0 * efolds / g)
    res["extrap"] = dict(rate_slope_per_yr2=g, zero_after_s4_yr=-s4["rate_first_per_yr"] / g, s4_to_s5_yr=s4["before_end_yr"] - s5["before_end_yr"], efolds_floor_to_first_row=efolds,
                         time_from_zero_yr=tau, rate_then_per_yr=g * tau, rate_seen_per_yr=s5["rate_first_per_yr"])
    v = [float(l.split()[-1]) for f in ("rss.log", "rss2.log") for l in open(os.path.join(HERE, W, "wm_955_rate", f)) if "julia_rss_GB" in l]
    res["rss_peak_GB"] = max(v)
    for k in ("spin_zero_fixed_state", "drate_dspin_fixed_state", "extrap", "rss_peak_GB"):
        print(k, res[k])
    json.dump(res, open(os.path.join(OUT, "e72.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
