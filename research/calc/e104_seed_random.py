"""E104: 準位ごとに独立な種を入れたとき、枝はどんな確率で決まるか(2026-12-27)。

  ~/miniforge3/bin/python3 e104_seed_random.py plan      ジョブを out/work/e104_seed/e<幅>/r<番号>/jobs.tsv に書く
  zsh e104_seed_random.sh <1 点の上限の秒> <並べる数>    解く
  ~/miniforge3/bin/python3 e104_seed_random.py analyze   out/e104_seed_random.json

点は E101・E103 と同じ 10 点(alpha = 0.186、M = 30、生まれたスピン 0.99)。
準位 i の最初の占有数を、量子 1 個の (1 + 幅 × u_i) 倍にする。u_i は 0 以上 1 未満の一様な乱数で、準位ごとに独立。
占有数の下限は量子 1 個のまま(E103 と違い、下限は動かさない)。幅は 0.01 と 1、乱数の組は幅ごとに 16 通り。
1 つの乱数の組を 10 点に共通に使う。枝の見分けは E101 と同じ。

系列 "0.01" と "1" の乱数は、組の番号 r について独立でない(準位ごとに、r が 1 増えると u_i が決まった量だけずれる。
種の空間を 1 本の線に沿ってなぞる走査になっている)。系列 "1mix" は幅 1 で、(r, i) ごとに混ぜた独立な乱数を使う。
"""
import json
import os
import sys

import e100_boundary as E
import e101_branch_tol as E101
import e85_offnode as E85

OUT = os.path.join(E.HERE, "out", "work", "e104_seed")
EPS = ("0.01", "1", "1mix")
NR = 16
XS = E101.XS
C0 = E101.C0


def rdir(e, r, x):
    return os.path.join(OUT, "e" + e, "r%02d" % r, "f%.8f" % x)


def plan():
    for e in EPS:
        for r in range(1, NR + 1):
            d = os.path.join(OUT, "e" + e, "r%02d" % r)
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "jobs.tsv"), "w") as fh:
                for x in XS:
                    fh.write("\t".join(E85.args_of(E.M, C0, E.ALPHA, 10.0 ** x, rdir(e, r, x))) + "\n")


def analyze():
    out = dict(chi0=C0, eps=EPS, n_realizations=NR, rows=[])
    for x in XS:
        kind = "f" if os.path.isdir(E.rdir(C0, x, "f")) else "s"
        v0, _, _ = E101.val(E.rdir(C0, x, kind))
        row = dict(log10f=x, e100="fast" if v0 + 2 * x < 26.1 else "slow")
        for e in EPS:
            vs = []
            for r in range(1, NR + 1):
                v, ok, n = E101.val(rdir(e, r, x))
                if v is not None and ok:
                    vs.append(v + 2 * x)
            fast = [v for v in vs if v < 26.1]
            slow = [v for v in vs if v >= 26.1]
            row["eps_" + e] = dict(n=len(vs), n_fast=len(fast), pattern="".join("f" if v < 26.1 else "s" for v in vs),
                                   fast_range=[min(fast), max(fast)] if fast else None, slow_range=[min(slow), max(slow)] if slow else None)
        out["rows"].append(row)
        print("%.8f" % x, row["e100"][0], *("| eps %s: %d/%d %s" % (e, row["eps_" + e]["n_fast"], row["eps_" + e]["n"], row["eps_" + e]["pattern"]) for e in EPS))
    for e in EPS:
        n = sum(r["eps_" + e]["n"] for r in out["rows"])
        out["total_" + e] = dict(n=n, n_fast=sum(r["eps_" + e]["n_fast"] for r in out["rows"]),
                                 points_mixed=sum(0 < r["eps_" + e]["n_fast"] < r["eps_" + e]["n"] for r in out["rows"]))
        print(e, out["total_" + e])
    json.dump(out, open(os.path.join(E.HERE, "out", "e104_seed_random.json"), "w"), indent=1)


if __name__ == "__main__":
    {"plan": plan, "analyze": analyze}[sys.argv[1]]()
