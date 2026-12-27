"""E101: E100 の 2 つの枝は、解き手の許容誤差で入れ替わるか(2026-12-26)。

  ~/miniforge3/bin/python3 e101_branch_tol.py plan      ジョブを out/work/e101_tol/t<倍率>/jobs_<i>.tsv に書く
  zsh e101_branch_tol.sh <1 点の上限の秒>               解く(許容誤差の倍率ごとに 5 本ずつ)
  ~/miniforge3/bin/python3 e101_branch_tol.py analyze   out/e101_branch_tol.json

点: E100 の細かい走査(alpha = 0.186、M = 30、生まれたスピン 0.99)から 10 点。枝が 1 点ごとに入れ替わる所(log10 f = 14.764〜14.791 の 7 点)と、
別の入れ替わり(14.8125、14.8145)、速い枝が続く所の 1 点(14.830)。許容誤差の倍率は 1、0.1、0.01(E95 と同じ変え方。時間積分はそのまま)。
枝の見分け: スピン 0.5 を下回る時刻 mu T の log10 に 2 log10 f を足した量(E100 と同じ)。速い枝は約 25.47、遅い枝は約 26.72。
"""
import json
import os
import sys

import numpy as np

import e100_boundary as E
import e85_offnode as E85
import wmtab

OUT = os.path.join(E.HERE, "out", "work", "e101_tol")
C0 = 0.99
XS = [14.76367188, 14.77539062, 14.77929688, 14.78125, 14.78320312, 14.78710938, 14.79101562, 14.8125, 14.81445312, 14.83007812]
TOLS = ("1", "0.1", "0.01")


def rdir(tol, x):
    return os.path.join(OUT, "t" + tol, "f%.8f" % x)


def plan():
    for tol in TOLS:
        d = os.path.join(OUT, "t" + tol)
        os.makedirs(d, exist_ok=True)
        for i in range(5):
            with open(os.path.join(d, "jobs_%d.tsv" % i), "w") as fh:
                for x in XS[i::5]:
                    fh.write("\t".join(E85.args_of(E.M, C0, E.ALPHA, 10.0 ** x, rdir(tol, x))) + "\n")


def val(d):
    r = wmtab.read_run(d)
    if r is None:
        return None, None, None
    chi = np.minimum.accumulate(r["chi"])
    b = np.flatnonzero(chi < 0.5)
    return (float(np.log10(r["t"][b[0]] * E.MU)) if len(b) else None), bool(r["success"]), int(len(r["t"]))


def analyze():
    rows = []
    for x in XS:
        kind = "f" if os.path.isdir(E.rdir(C0, x, "f")) else "s"
        v0, _, _ = val(E.rdir(C0, x, kind))
        row = dict(log10f=x, e100=dict(v=v0 + 2 * x, branch="fast" if v0 + 2 * x < 26.1 else "slow"))
        for tol in TOLS:
            v, ok, n = val(rdir(tol, x))
            row["tol_" + tol] = None if v is None else dict(v=v + 2 * x, branch="fast" if v + 2 * x < 26.1 else "slow", finished=ok, n_saved=n)
        rows.append(row)
        print("%.8f" % x, "E100", row["e100"]["branch"], "%.4f" % row["e100"]["v"], *("| %s %s %.4f" % (t, row["tol_" + t]["branch"], row["tol_" + t]["v"]) if row["tol_" + t] else "| %s none" % t for t in TOLS))
    ok = [r for r in rows if all(r["tol_" + t] for t in TOLS)]
    out = dict(chi0=C0, alpha=E.ALPHA, M=E.M, rows=rows, points_all_solved=len(ok),
               same_as_e100_at_tol1=sum(r["tol_1"]["branch"] == r["e100"]["branch"] for r in ok),
               changed_1_to_0p1=sum(r["tol_1"]["branch"] != r["tol_0.1"]["branch"] for r in ok), changed_0p1_to_0p01=sum(r["tol_0.1"]["branch"] != r["tol_0.01"]["branch"] for r in ok),
               fast_count={t: sum(r["tol_" + t]["branch"] == "fast" for r in ok) for t in TOLS})
    print({k: v for k, v in out.items() if k != "rows"})
    json.dump(out, open(os.path.join(E.HERE, "out", "e101_branch_tol.json"), "w"), indent=1)


if __name__ == "__main__":
    {"plan": plan, "analyze": analyze}[sys.argv[1]]()
