"""E106: 占有数の下限を小さくしていくと、枝は落ち着くか(2026-12-28)。

  ~/miniforge3/bin/python3 e106_floor_down.py plan      ジョブを out/work/e106_floor/f<下限>/jobs_<i>.tsv に書く
  zsh e106_floor_down.sh <1 点の上限の秒> <並べる数>    解く
  ~/miniforge3/bin/python3 e106_floor_down.py analyze   out/e106_floor_down.json

点は E101・E103 と同じ 10 点。種は量子 1 個のまま、下限だけを量子 1 個の 0.1、0.01、0.001、1e-6 倍にする(全準位で同じ)。
下限 1 は E103 の倍率 1、下限 0.5 は E105 の結果を並べる。枝の見分けは E101 と同じ。
"""
import json
import os
import sys

import e100_boundary as E
import e101_branch_tol as E101
import e103_seed as E103
import e105_seed_floor as E105
import e85_offnode as E85

OUT = os.path.join(E.HERE, "out", "work", "e106_floor")
FLOORS = ("0.1", "0.01", "0.001", "1e-6")
XS = E101.XS
C0 = E101.C0


def rdir(f, x):
    return os.path.join(OUT, "f" + f, "f%.8f" % x)


def plan():
    for f in FLOORS:
        d = os.path.join(OUT, "f" + f)
        os.makedirs(d, exist_ok=True)
        for i in range(5):
            with open(os.path.join(d, "jobs_%d.tsv" % i), "w") as fh:
                for x in XS[i::5]:
                    fh.write("\t".join(E85.args_of(E.M, C0, E.ALPHA, 10.0 ** x, rdir(f, x))) + "\n")


def one(d, x):
    v, ok, n = E101.val(d)
    if v is None:
        return "?", None
    return ("f" if v + 2 * x < 26.1 else "s") if ok else "c", v + 2 * x


def analyze():
    dirs = {"1": lambda x: E103.rdir("1", x), "0.5": lambda x: E105.rdir("1", "0.5", x)}
    for f in FLOORS:
        dirs[f] = lambda x, f=f: rdir(f, x)
    pat, vals = {}, {}
    for k, fn in dirs.items():
        r = [one(fn(x), x) for x in XS]
        pat[k] = "".join(a for a, _ in r)
        vals[k] = [b for _, b in r]
        print("floor %-6s %s  changed from floor 1: %d" % (k, pat[k], sum(a != b for a, b in zip(pat[k], pat["1"]))))
    ks = list(dirs)
    out = dict(chi0=C0, log10f=XS, pattern=pat, value=vals,
               same_as_next={ks[i] + " vs " + ks[i + 1]: sum(a == b for a, b in zip(pat[ks[i]], pat[ks[i + 1]])) for i in range(len(ks) - 1)})
    print(out["same_as_next"])
    json.dump(out, open(os.path.join(E.HERE, "out", "e106_floor_down.json"), "w"), indent=1)


if __name__ == "__main__":
    {"plan": plan, "analyze": analyze}[sys.argv[1]]()
