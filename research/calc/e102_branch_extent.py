"""E102: 枝の行き来(E100・E101)は、ほかの alpha と f でも起きるか(2026-12-26)。

  ~/miniforge3/bin/python3 e102_branch_extent.py plan      ジョブを out/work/e102_ext/jobs/r1/jobs_<i>.tsv に書く
  zsh e102_branch_extent.sh 1 <1 点の上限の秒>             解く(5 本ずつ)
  ~/miniforge3/bin/python3 e102_branch_extent.py analyze   out/e102_branch_extent.json

表の f の軸の跳び(E97、out/e97_lines.json)のうち、大きいもの(1 dex 以上)のある区間を中心に 20 区間を選び、区間ごとに 16 点
(log10 f の刻み 0.0156)を直接解く。M = 30 Msun、生まれたスピン 0.99。解き方は表と同じ。
となりあう 2 点のあいだで、スピンの水準 240 段のうち 12 以上で時刻が 0.3 dex を越えて違えば「入れ替わり」と数える(E100 と同じ規則。刻みが細かいので傾向は引かない)。
区間の分け方: 入れ替わり 0 = この刻みでは連続(上限の時間で止まった点があれば「届いた水準までは連続」)、1 = 境目が 1 つ、
2 以上で向きが交互 = 行き来、2 以上で向きが同じ = 急な連続変化。
"""
import json
import os
import sys

import numpy as np

import e100_boundary as E
import e85_offnode as E85
import reftab8 as R8
import wmtab

OUT = os.path.join(E.HERE, "out", "work", "e102_ext")
C0 = 0.99
M = 30.0
NP = 16
CELLS = {12: [14.0, 14.25, 14.75, 15.0, 15.25], 13: [14.0, 15.25], 15: [14.75, 15.5], 16: [15.25, 15.5], 17: [17.0, 18.0], 18: [16.0, 16.25, 16.75], 20: [16.0, 16.5], 21: [16.25, 16.5]}


def a_of(k):
    return float(R8.A_NODES[21 + k])                         # k = 12 -> 0.1554 ... 21 -> 0.3490


def xs_of(lo):
    return [round(lo + 0.25 * (i + 0.5) / NP, 8) for i in range(NP)]


def rdir(k, x):
    return os.path.join(OUT, "a%02d" % k, "f%.8f" % x)


def plan():
    todo = [(k, x) for k, los in CELLS.items() for lo in los for x in xs_of(lo)]
    d = os.path.join(OUT, "jobs", "r1")
    os.makedirs(d, exist_ok=True)
    for i in range(5):
        with open(os.path.join(d, "jobs_%d.tsv" % i), "w") as fh:
            for k, x in todo[i::5]:
                fh.write("\t".join(E85.args_of(M, C0, a_of(k), 10.0 ** x, rdir(k, x))) + "\n")
    print(len(todo), {k: round(a_of(k), 4) for k in CELLS})


def curve(d, mu):
    r = wmtab.read_run(d)
    if r is None or len(r["t"]) < 5:
        return None
    lt = np.log10(r["t"] * mu)
    chi = np.minimum.accumulate(r["chi"])
    L = E.levels(C0)
    idx = np.searchsorted(-chi, -L, side="right")
    out = np.full(E.NLEV, np.inf if r["success"] else np.nan)
    ok = idx < len(chi)
    i1 = idx[ok]; i0 = np.maximum(i1 - 1, 0)
    ca, cb = chi[i0], chi[i1]
    w = np.where(ca > cb, (ca - L[ok]) / np.where(ca > cb, ca - cb, 1.0), 1.0)
    out[ok] = np.where(i1 == 0, lt[0], lt[i0] + np.clip(w, 0, 1) * (lt[i1] - lt[i0]))
    return out


def analyze():
    e97 = {round(p["alpha"], 4): {w[0]: w[2] for w in p["where"]} for p in json.load(open(os.path.join(E.HERE, "out", "e97_lines.json")))["f_jumps_per_alpha_node"]}
    rows = []
    for k, los in CELLS.items():
        a = a_of(k); mu = a / (wmtab.GNEW * M)
        for lo in los:
            cs = [(x, curve(rdir(k, x), mu)) for x in xs_of(lo)]
            good = [(x, c) for x, c in cs if c is not None and np.isfinite(c).sum() >= 24]       # 水準の 1 割以上に届いた点だけ
            sw = []
            for (xa, la), (xb, lb) in zip(good[:-1], good[1:]):
                j, dd, big = E.is_jump(xa, la, xb, lb, 0.0)
                if j:
                    sw.append(dict(log10f=0.5 * (xa + xb), median_dex=float(np.median(dd[big])), levels=int(big.sum())))
            sg = {np.sign(w["median_dex"]) for w in sw}
            ncap = len([1 for _, c in good if np.isnan(c).any()])                               # 上限の時間で止まった点(届いた水準までしか比べられない)
            nlev = [int(np.isfinite(c).sum()) for _, c in good]
            kind = ("no data" if len(good) < 4 else ("continuous" if ncap == 0 else "continuous up to the reached levels") if not sw else "single boundary" if len(sw) == 1
                    else "steep change" if len(sg) == 1 else "alternating")
            rows.append(dict(alpha=a, cell=[lo, lo + 0.25], table_jump_dex=e97.get(round(a, 4), {}).get(lo), solved=len([1 for _, c in cs if c is not None]), usable=len(good),
                             stopped_early=len([1 for _, c in cs if c is not None and np.isnan(c).any()]), usable_stopped_early=ncap, levels_reached=[min(nlev), max(nlev)] if nlev else None, switches=len(sw), kind=kind, where=sw))
            print("%.4f [%.2f, %.2f] table %s  usable %2d  capped %2d  levels %s  switches %d  %s  %s" % (a, lo, lo + 0.25, rows[-1]["table_jump_dex"], len(good), ncap, rows[-1]["levels_reached"], len(sw), kind, [(round(s["log10f"], 3), round(s["median_dex"], 2), s["levels"]) for s in sw]))
    out = dict(chi0=C0, M=M, points_per_cell=NP, step_dex=0.25 / NP, rows=rows, counts={k: sum(r["kind"] == k for r in rows) for k in ("alternating", "single boundary", "steep change", "continuous", "continuous up to the reached levels", "no data")})
    print(out["counts"])
    json.dump(out, open(os.path.join(E.HERE, "out", "e102_branch_extent.json"), "w"), indent=1)


if __name__ == "__main__":
    {"plan": plan, "analyze": analyze}[sys.argv[1]]()
