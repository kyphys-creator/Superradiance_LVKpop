"""E49: 連分数法で作った n = 9 の表を、公開コードの固有値の計算(手がかりは実部だけ)で抜き取りで確かめる。
  run [nproc] : 準位ごとに 3 点(alpha は格子の 0.3 と 0.5 にいちばん近い行、スピンは格子の 0.3・0.7・0.9 にいちばん近い列)-> out/work/e49/spot_*.log
  collect     : out/e49_spot.json
実行: research/calc から。julia は 1 本あたり RSS 数 GB なので nproc は小さく。
"""
import glob
import json
import os
import re
import subprocess
import sys

import numpy as np

import e49_sr_tables as E

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "out", "work", "e49")
CODE = os.path.join(HERE, "..", "..", "Refs", "code")
PICK = [(0.3, 0.3), (0.3, 0.9), (0.5, 0.7)]


def omega_at(lv, al_t, a):
    """alpha の小さい側から順に進んで、(al_t, a) の omega。"""
    als, _ = E.grid_for("new", lv)
    prev = None
    for al in als[als <= al_t * (1 + 1e-12)]:
        g = None if prev is None else prev[1] + E.hyd(al, lv, a) - E.hyd(prev[0], lv, a)
        w, how = E.solve(al, a, lv, g)
        if how < 2:
            prev = (al, w)
    return prev[1]


def part_run(nproc):
    procs = []
    for k, lv in enumerate(E.LEVELS["new"]):
        als, sps = E.grid_for("new", lv)
        pf = os.path.join(WORK, "spot_%s.pts" % E.name(lv))
        with open(pf, "w") as f:
            for al0, a0 in PICK:
                al, a = als[np.argmin(abs(als - al0))], sps[np.argmin(abs(sps - a0))]
                w = omega_at(lv, al, a)
                f.write("%d %d %d %r %r %r\n" % (lv + (float(al), float(a), w.real)))
        lf = open(os.path.join(WORK, "spot_%s.log" % E.name(lv)), "w")
        procs.append(subprocess.Popen(["julia", "--project=" + os.path.join(CODE, "wm_env"), os.path.join(HERE, "e49_sr_guided.jl"),
                                       os.path.join(CODE, "wm_zerofix", "src"), pf], stdout=lf, stderr=subprocess.STDOUT))
        if len(procs) >= nproc:
            procs.pop(0).wait()
    for p in procs:
        p.wait()


def part_collect():
    out = []
    for f in sorted(glob.glob(os.path.join(WORK, "spot_*.log"))):
        for ln in open(f, errors="replace"):
            m = re.match(r"GUIDED (\d+) (\d+) (\d+) (\S+) (\S+) (\S+) (\S+) (\S+)", ln)
            if not m:
                continue
            lv = tuple(int(m.group(i)) for i in (1, 2, 3))
            al, a, wR, wI, t = (float(m.group(i)) for i in (4, 5, 6, 7, 8))
            nm = E.name(lv)
            w, how = E.solve(al, a, lv, wR + 0j)       # 表づくりと同じ計算を、その点でじかに
            out.append(dict(level=nm, alpha=al, a=a, cheby_wR=wR, cheby_wI=wI, leaver_wI=w.imag, how=how, ratio_minus_1=(wI / w.imag - 1) if wI != 0 else None,
                            dwR=wR - w.real, secs=t, source=os.path.basename(f)))
            print("%s alpha %.4f a %.4f cheby %.6e leaver %.6e ratio-1 %s dwR %.1e how %d  %.0f s" % (nm, al, a, wI, w.imag, ("%.1e" % (wI / w.imag - 1)) if wI != 0 else "cheby=0", wR - w.real, how, t))
    json.dump(out, open(os.path.join(HERE, "out", "e49_spot.json"), "w"), indent=1)


if __name__ == "__main__":
    part_run(int(sys.argv[2]) if len(sys.argv) > 2 else 3) if sys.argv[1] == "run" else part_collect()
