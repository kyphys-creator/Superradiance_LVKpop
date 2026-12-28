"""E105: E103 の枝の入れ替わりは、種の大きさから来るのか、占有数の下限から来るのか(2026-12-28)。

  ~/miniforge3/bin/python3 e105_seed_floor.py plan      ジョブを out/work/e105_sf/<系列>/jobs_<i>.tsv に書く
  zsh e105_seed_floor.sh <1 点の上限の秒> <並べる数>    解く
  ~/miniforge3/bin/python3 e105_seed_floor.py analyze   out/e105_seed_floor.json

点は E101・E103 と同じ 10 点。系列の名前は s<種の倍率>_f<下限の倍率>(どちらも量子 1 個を 1 とする。全準位で同じ)。
  種だけ: s2_f1、s4_f1、s10_f1、s100_f1   下限だけ: s1_f0.5、s1_f2
E103 は種と下限を一緒に動かした(s2_f2 など)。枝の見分けは E101 と同じ。
"""
import json
import os
import sys

import e100_boundary as E
import e101_branch_tol as E101
import e103_seed as E103
import e85_offnode as E85

OUT = os.path.join(E.HERE, "out", "work", "e105_sf")
SERIES = (("2", "1"), ("4", "1"), ("10", "1"), ("100", "1"), ("1", "0.5"), ("1", "2"))
XS = E101.XS
C0 = E101.C0


def name(s, f):
    return "s%s_f%s" % (s, f)


def rdir(s, f, x):
    return os.path.join(OUT, name(s, f), "f%.8f" % x)


def plan():
    for s, f in SERIES:
        d = os.path.join(OUT, name(s, f))
        os.makedirs(d, exist_ok=True)
        for i in range(5):
            with open(os.path.join(d, "jobs_%d.tsv" % i), "w") as fh:
                for x in XS[i::5]:
                    fh.write("\t".join(E85.args_of(E.M, C0, E.ALPHA, 10.0 ** x, rdir(s, f, x))) + "\n")
    print(" ".join(name(s, f) for s, f in SERIES))


def br(d, x):
    v, ok, n = E101.val(d)
    return None if v is None or not ok else ("f" if v + 2 * x < 26.1 else "s")


def analyze():
    cols = {"s1_f1": lambda x: br(E103.rdir("1", x), x)}
    for k in ("0.5", "2", "4", "10", "100"):
        cols["s%s_f%s" % (k, k)] = lambda x, k=k: br(E103.rdir(k, x), x)
    for s, f in SERIES:
        cols[name(s, f)] = lambda x, s=s, f=f: br(rdir(s, f, x), x)
    pat = {k: "".join(fn(x) or "?" for x in XS) for k, fn in cols.items()}
    for k, p in pat.items():
        print("%-10s %s  changed from s1_f1: %d" % (k, p, sum(a != b for a, b in zip(p, pat["s1_f1"]))))
    same = lambda a, b: sum(x == y for x, y in zip(pat[a], pat[b]))
    out = dict(chi0=C0, log10f=XS, pattern=pat, changed_from_base={k: sum(a != b for a, b in zip(p, pat["s1_f1"])) for k, p in pat.items()},
               seed_only_same_as_both={k: same("s%s_f1" % k, "s%s_f%s" % (k, k)) for k in ("2", "4", "10", "100")},
               floor2_same_as_both2=same("s1_f2", "s2_f2"), floor05_same_as_both05=same("s1_f0.5", "s0.5_f0.5"), floor05_same_as_base=same("s1_f0.5", "s1_f1"))
    print({k: v for k, v in out.items() if k not in ("pattern", "log10f")})
    json.dump(out, open(os.path.join(E.HERE, "out", "e105_seed_floor.json"), "w"), indent=1)


if __name__ == "__main__":
    {"plan": plan, "analyze": analyze}[sys.argv[1]]()
