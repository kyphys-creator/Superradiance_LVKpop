"""E103: 枝は、種の大きさで入れ替わるか(2026-12-27)。

  ~/miniforge3/bin/python3 e103_seed.py plan      ジョブを out/work/e103_seed/s<倍率>/jobs_<i>.tsv に書く
  zsh e103_seed.sh <1 点の上限の秒>               解く(種の倍率ごとに 5 本ずつ)
  ~/miniforge3/bin/python3 e103_seed.py analyze   out/e103_seed.json

点は E101 と同じ 10 点(alpha = 0.186、M = 30、生まれたスピン 0.99。E100 の走査で速い枝 5 点、遅い枝 5 点)。
種(各準位の最初の占有数。公開コードでは量子 1 個 = 1/(G M^2) で、占有数の下限にも同じ値を使う)に倍率 0.5、1、2、4、10、100 をかける。
全準位に同じ倍率で、下限も一緒に動く。解き方は表と同じ(src は wm_n9 の写しに、倍率を読む 1 行を足したもの)。
枝の見分けは E101 と同じ: スピン 0.5 を下回る時刻 mu T の log10 に 2 log10 f を足した量。速い枝は約 25.47、遅い枝は約 26.72。
"""
import json
import os
import sys

import e100_boundary as E
import e101_branch_tol as E101
import e85_offnode as E85

OUT = os.path.join(E.HERE, "out", "work", "e103_seed")
SCALES = ("0.5", "1", "2", "4", "10", "100")
XS = E101.XS
C0 = E101.C0


def rdir(s, x):
    return os.path.join(OUT, "s" + s, "f%.8f" % x)


def plan():
    for s in SCALES:
        d = os.path.join(OUT, "s" + s)
        os.makedirs(d, exist_ok=True)
        for i in range(5):
            with open(os.path.join(d, "jobs_%d.tsv" % i), "w") as fh:
                for x in XS[i::5]:
                    fh.write("\t".join(E85.args_of(E.M, C0, E.ALPHA, 10.0 ** x, rdir(s, x))) + "\n")


def analyze():
    rows = []
    for x in XS:
        kind = "f" if os.path.isdir(E.rdir(C0, x, "f")) else "s"
        v0, _, _ = E101.val(E.rdir(C0, x, kind))
        row = dict(log10f=x, e100=dict(v=v0 + 2 * x, branch="fast" if v0 + 2 * x < 26.1 else "slow"))
        for s in SCALES:
            v, ok, n = E101.val(rdir(s, x))
            row["seed_" + s] = None if v is None else dict(v=v + 2 * x, branch="fast" if v + 2 * x < 26.1 else "slow", finished=ok, n_saved=n)
        rows.append(row)
        print("%.8f" % x, "E100", row["e100"]["branch"][0], *("| %s %s %.3f" % (s, row["seed_" + s]["branch"][0], row["seed_" + s]["v"]) if row["seed_" + s] else "| %s none" % s for s in SCALES))
    done = [r for r in rows if all(r["seed_" + s] for s in SCALES)]
    out = dict(chi0=C0, scales=SCALES, rows=rows,
               control_same_as_e100=sum(r["seed_1"]["branch"] == r["e100"]["branch"] for r in rows if r["seed_1"]),
               control_max_dex=max([abs(r["seed_1"]["v"] - r["e100"]["v"]) for r in rows if r["seed_1"]] or [None]),
               changed={s: sum(r["seed_" + s]["branch"] != r["seed_1"]["branch"] for r in done) for s in SCALES if s != "1"},
               points_with_any_change=sum(any(r["seed_" + s]["branch"] != r["seed_1"]["branch"] for s in SCALES) for r in done), n_complete=len(done),
               fast_share={s: sum(r["seed_" + s]["branch"] == "fast" for r in done) for s in SCALES},
               unfinished=sum(1 for r in rows for s in SCALES if r["seed_" + s] and not r["seed_" + s]["finished"]))
    print({k: v for k, v in out.items() if k != "rows"})
    json.dump(out, open(os.path.join(E.HERE, "out", "e103_seed.json"), "w"), indent=1)


if __name__ == "__main__":
    {"plan": plan, "analyze": analyze}[sys.argv[1]]()
