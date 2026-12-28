"""E108: ほかの alpha の行き来の範囲でも、同じ準位が上がっては落ちているか(2026-12-28)。

  ~/miniforge3/bin/python3 e108_levels_alpha.py      out/e108_levels_alpha.json

新しく解かない。E102 の 320 回の実行の記録(準位ごとの占有数の時間変化)を読む。数え方は E107 と同じ:
占有数は量子 1 個を 1 とし、「上がる」は 10^30 を上へ横切ること。記録された時刻の点をそのまま使う(内挿しない)。
枝は、E102 と同じく、スピンが決まった値を下回る時刻で見分ける(ここでは、スピン 0.5 を下回る時刻に 2 log10 f を足した量)。
"""
import glob
import json
import os
from collections import Counter
from multiprocessing import Pool

import numpy as np

import e100_boundary as E
import e102_branch_extent as E102
import wmtab

THR = 30.0


def one(args):
    k, x = args
    d = E102.rdir(k, x)
    fs = glob.glob(os.path.join(d, "States_*.dat"))
    if not fs:
        return dict(k=k, x=x, ok=False)
    bn = os.path.basename(fs[0])[7:]
    S, t, a = np.loadtxt(fs[0]), np.loadtxt(os.path.join(d, "Time_" + bn)), np.loadtxt(os.path.join(d, "Spin_" + bn))
    m = [tuple(int(v) for v in r[:3]) for r in np.loadtxt(os.path.join(d, "Modes_" + bn))]
    q = S[0, 0]
    up = np.log10(np.maximum(S, 1e-300) / q) > THR
    ev = []
    for i in range(len(m)):
        ch = np.diff(up[i].astype(int))
        ev += [(float(t[j + 1]), 1 if ch[j] > 0 else -1, m[i]) for j in np.where(ch != 0)[0]]
    ev.sort()
    rises = Counter(e[2] for e in ev if e[1] > 0)
    mu = E102.a_of(k) / (wmtab.GNEW * E102.M)
    below = np.where(a < 0.5)[0]
    v = float(np.log10(t[below[0]] * mu) + 2 * x) if len(below) else None
    w = wmtab.read_run(d)
    return dict(k=k, x=x, ok=True, finished=bool(w and w["success"]), spin_end=float(a[-1]), t_end=float(t[-1]), v=v,
                rises={"%d%d%d" % l: n for l, n in rises.most_common()}, n_rises=int(sum(rises.values())),
                seq=[[e[0], e[1], "%d%d%d" % e[2]] for e in ev])


def main():
    jobs = [(k, x) for k, los in E102.CELLS.items() for lo in los for x in E102.xs_of(lo)]
    with Pool(8) as p:
        res = p.map(one, jobs, chunksize=4)
    by = {(r["k"], r["x"]): r for r in res}
    rows = []
    for k, los in E102.CELLS.items():
        for lo in los:
            rs = [by[(k, x)] for x in E102.xs_of(lo)]
            rs = [r for r in rs if r["ok"]]
            top = Counter()
            for r in rs:
                for l, n in r["rises"].items():
                    top[l] = max(top[l], n)
            osc = [l for l, n in top.most_common() if n >= 3]
            pairs = []
            for a, b in zip(rs[:-1], rs[1:]):
                sa, sb = [e[1:] for e in a["seq"]], [e[1:] for e in b["seq"]]
                n = 0
                while n < min(len(sa), len(sb)) and sa[n] == sb[n]:
                    n += 1
                jump = None if a["v"] is None or b["v"] is None else b["v"] - a["v"]
                pairs.append(dict(x=[a["x"], b["x"]], n_same=n, n_a=len(sa), n_b=len(sb), t_first_different_yr=a["seq"][n][0] if n < len(sa) else None, jump_dex=jump))
            sw = [p for p in pairs if p["jump_dex"] is not None and abs(p["jump_dex"]) > 0.3]
            row = dict(alpha=E102.a_of(k), cell=[lo, lo + 0.25], runs=len(rs), finished=sum(r["finished"] for r in rs),
                       n_rises=[min(r["n_rises"] for r in rs), int(np.median([r["n_rises"] for r in rs])), max(r["n_rises"] for r in rs)] if rs else None,
                       levels_rising_3_or_more={l: [min(r["rises"].get(l, 0) for r in rs), max(r["rises"].get(l, 0) for r in rs)] for l in osc[:6]},
                       spin_end=[min(r["spin_end"] for r in rs), max(r["spin_end"] for r in rs)] if rs else None,
                       pairs_branch_change=len(sw), same_events_before_change=[p["n_same"] for p in sw], t_first_different_yr=[p["t_first_different_yr"] for p in sw],
                       pairs_same_order_whole_run=sum(p["n_same"] == p["n_a"] == p["n_b"] for p in pairs), pairs=len(pairs))
            rows.append(row)
            print("a=%.3f [%5.2f,%5.2f] fin %2d/%2d rises %s osc %s | branch changes %d, same events before %s, t %s | same order %d/%d" % (
                row["alpha"], lo, lo + 0.25, row["finished"], row["runs"], row["n_rises"], row["levels_rising_3_or_more"], len(sw), row["same_events_before_change"],
                ["%.3g" % t if t else None for t in row["t_first_different_yr"]], row["pairs_same_order_whole_run"], row["pairs"]))
    json.dump(dict(threshold_log10=THR, rows=rows), open(os.path.join(E.HERE, "out", "e108_levels_alpha.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
