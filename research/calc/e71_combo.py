"""E71: つり合いの解法と時計の置き直しの組み合わせ、7-2-2 が跳びを止める仕組み(2026-12-07、ユーザー「つり合いの解法と組む」「7-2-2 を調べる」)。

実行(git に入れない)を読む:
  out/work/wm_rebase_qss/qss  : 止まる 0.27 年前の状態から、NL_AVG=1 NL_QSS=1 NL_T_REBASE=1、上限 900 秒
  out/work/wm_rebase_qss/tail : E70 の実行の終わりの状態から、同じ設定
  out/work/wm_rebase/back     : E70 の実行(つり合いの解法なし)。7-2-2 の動きと、跳びの長さの並びを読む
出力は out/e71.json。実行: research/calc から `python3 e71_combo.py`。公開コードの値は写さない。
"""
import collections
import json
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
RC = r"solver retcode: (\w+)\s+t_end = (\S+) of (\S+)\s+\[setup \S+ s, integration (\S+) s"
JP = r"avg jump \d+: t (\S+) -> (\S+)\s+window (\S+) yr .*?limit (\S+)\s+fac"
NJ = r"avg: no jump at t = (\S+) \(dt (\S+) < 4 windows of (\S+), limit (\S+)\)"


def kept_jumps(txt):
    j = [(float(a), float(b), float(c), d) for a, b, c, d in re.findall(JP, txt)]
    return [x for k, x in enumerate(j) if k == len(j) - 1 or j[k + 1][0] != x[0]]


def lab(q):
    return "-".join(map(str, q))


def run(d):
    txt = open(os.path.join(HERE, d, "run.log"), errors="replace").read()
    t0 = float(re.search(r"t_start=(\S+)", txt).group(1))
    r = re.search(RC, txt)
    j = kept_jumps(txt)
    nj = re.findall(NJ, txt)
    nb = re.findall(r"qss: no balance point at t = \S+ \(residual (\S+) /yr after (\d+) iterations", txt)
    qs = re.findall(r"qss end \d+: t = (\S+)\s+after (\d+) steps \((.*?)\)", txt)
    q0 = re.findall(r"qss start \d+: t = (\S+)", txt)
    t, S, chi, M, modes = read_wm(os.path.join(HERE, d))
    L = np.log(np.maximum(S, 1e-300))
    mm = [tuple(x[:3]) for x in modes]
    out = dict(dir=d, t_start_yr=t0, retcode=r.group(1), advanced_yr=float(r.group(2)) - t0, integration_s=float(r.group(4)), unstable_warning=("dt was forced below" in txt),
               clock_restarts=int(re.search(r"rebase: (\d+) clock restarts", txt).group(1)),
               jumps_kept=len(j), jump_len_sum_yr=float(sum(x[1] - x[0] for x in j)), jump_limit=dict(collections.Counter(x[3] for x in j)),
               no_jump=len(nj), nojump_limit=dict(collections.Counter(x[3] for x in nj)),
               qss_no_point=len(nb), qss_no_point_60it=sum(1 for x in nb if int(x[1]) == 60), qss_no_point_edge=sum(1 for x in nb if int(x[1]) < 60),
               qss_stretches=[dict(start_after_yr=float(a) - t0, length_yr=float(e) - float(a), steps=int(n), why=w) for a, (e, n, w) in zip(q0, qs)],
               spin_change=float(chi[-1] - chi[1]), top_end=[dict(level=lab(mm[i]), lnN=float(L[i, -1])) for i in np.argsort(-L[:, -1])[:8]],
               lnN_start_end={lab(q): [float(L[mm.index(q), 1]), float(L[mm.index(q), -1])] for q in [(6, 4, 3), (5, 3, 3), (6, 3, 3), (7, 2, 2)]})
    out["qss_attempts"] = out["qss_no_point"] + len(q0)
    return out, txt, t0, (t, L, mm)


def main():
    res = {}
    for nm in ("qss", "tail"):
        res[nm] = run(os.path.join(W, "wm_rebase_qss", nm, NODE))[0]
        print("\n==", nm, json.dumps(res[nm], ensure_ascii=False))
    v = [float(l.split()[-1]) for l in open(os.path.join(HERE, W, "wm_rebase_qss", "rss.log")) if "julia_rss_GB" in l]
    res["rss_peak_GB_two_runs"] = max(v)

    # --- the E70 run: how 7-2-2 moves and how the jumps are limited
    b, txt, t0, (t, L, mm) = run_plain(os.path.join(W, "wm_rebase", "back", NODE))
    res["e70_run"] = b
    print("\n== e70_run", json.dumps(b, ensure_ascii=False))
    json.dump(res, open(os.path.join(OUT, "e71.json"), "w"), indent=1, ensure_ascii=False)


def run_plain(d):
    txt = open(os.path.join(HERE, d, "run.log"), errors="replace").read()
    t0 = float(re.search(r"t_start=(\S+)", txt).group(1))
    j = kept_jumps(txt)
    nj = [(float(a), float(b), float(c), q) for a, b, c, q in re.findall(NJ, txt)]
    t, S, chi, M, modes = read_wm(os.path.join(HERE, d))
    L = np.log(np.maximum(S, 1e-300))
    mm = [tuple(x[:3]) for x in modes]
    i7 = mm.index((7, 2, 2))
    sl = np.diff(L[i7, 1:]) / np.diff(t[1:])
    late = (t[1:-1] - t0) > 1.0e4
    up = sl[late & (sl > 0)]
    # windows without a jump between two kept jumps, and the solved time between them
    gaps = [j[k + 1][0] - j[k][1] for k in range(len(j) - 1)]
    nwin = [sum(1 for x in nj if j[k][1] <= x[0] <= j[k + 1][0]) for k in range(len(j) - 1)]
    # 7-2-2 as the limit: the allowed length shrinks by half the time solved (cap = 0.25 + 0.5 (gap - 2), constant slope)
    run7 = [x for x in nj if x[3] == "7-2-2"]
    dd = [(run7[k + 1][1] - run7[k][1]) / (run7[k + 1][0] - run7[k][0]) for k in range(len(run7) - 1) if 0 < run7[k + 1][0] - run7[k][0] < 600]
    j643 = [x for x in j if x[3] == "6-4-3"]
    i5 = mm.index((5, 3, 3))
    out = dict(dir=d, rows=len(t), lnN_722_max=float(L[i7, 1:].max()), lnN_722_min_after_1e4yr=float(L[i7, 1:][(t[1:] - t0) > 1.0e4].min()),
               rise_slope_722_per_yr_median=float(np.median(up)), rise_slope_722_per_yr_minmax=[float(up.min()), float(up.max())], efold_yr=float(1.0 / np.median(up)),
               fall_slope_722_per_yr_min=float(sl[late].min()), top_lnN=float(L[:, 1:].max()),
               window_median_yr=float(np.median([x[2] for x in j] + [x[2] for x in nj])),
               solved_between_jumps_yr_median=float(np.median(gaps)), solved_between_jumps_yr_minmax=[float(min(gaps)), float(max(gaps))],
               windows_between_jumps_median=float(np.median(nwin)), windows_between_jumps_max=int(max(nwin)),
               allowed_len_change_per_yr_median=float(np.median(dd)),
               jumps_kept=len(j), no_jump=len(nj), windows_total=len(j) + len(nj), gain_if_every_window_jumped=(len(j) + len(nj)) / len(j),
               len_643_jumps_yr=[x[1] - x[0] for x in j643], lnN_533_start_end=[float(L[i5, 1]), float(L[i5, -1])])
    return out, txt, t0, (t, L, mm)


if __name__ == "__main__":
    main()
