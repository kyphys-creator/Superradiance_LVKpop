"""E49: 公開コードに配られている超放射の表(Imag_ergC_pos/neg_<nlm>.npz、Imag_zeroC_<nlm>.dat)の全部の点を、
このノートの連分数法(leaver.bound_state_mp)と比べる。表の値そのものは書き出さない(比と数だけ)。
  run <nproc> <nlm,nlm,...> : 準位ごとに out/work/e49/<nlm>.json
  collect                    : out/e49.json
実行: research/calc から  python3 e49_sr_leaver_check.py run 12 866,877,833
"""
import glob
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

import leaver
import sr

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
WORK = os.path.join(OUT, "work", "e49")
SVE = os.path.join(HERE, "..", "..", "Refs", "code", "wm_zerofix", "src", "rate_sve")
FLOOR = 1e-99


def one(job):
    n, l, m, al, a = job
    t = time.time()
    try:
        g = al * sr.omega_over_mu(al, n, l, m, a)
        w = complex(leaver.bound_state_mp(al, a, n, l, m, omega0=g + 0j))
        return (w.real, w.imag, time.time() - t, "")
    except Exception as e:   # noqa: BLE001
        return (float("nan"), float("nan"), time.time() - t, repr(e)[:80])


def part_run(nproc, names):
    os.makedirs(WORK, exist_ok=True)
    for nm in names:
        n, l, m = int(nm[0]), int(nm[1]), int(nm[2])
        P = np.load(os.path.join(SVE, "Imag_ergC_pos_%s.npz" % nm))
        N = np.load(os.path.join(SVE, "Imag_ergC_neg_%s.npz" % nm))
        jobs = [(n, l, m, float(P[i, j, 0]), float(P[i, j, 1])) for i in range(P.shape[0]) for j in range(P.shape[1])]
        t0 = time.time()
        with mp.Pool(nproc) as pool:
            res = pool.map(one, jobs, chunksize=4)
        rows = []
        for (job, r), p, q in zip(zip(jobs, res), P[:, :, 2].ravel(), N[:, :, 2].ravel()):
            tab = p if p > FLOOR else (-q if q > FLOOR else 0.0)      # 表の虚部(符号つき)。両方が床なら 0
            rows.append(dict(alpha=job[3], a=job[4], wR=r[0], wI=r[1], secs=r[2], err=r[3], tab_sign=int(np.sign(tab)),
                             both_set=bool(p > FLOOR and q > FLOOR), ratio=(tab / r[1] if tab != 0 and np.isfinite(r[1]) and r[1] != 0 else None)))
        json.dump(dict(level=nm, shape=list(P.shape[:2]), wall=time.time() - t0, rows=rows), open(os.path.join(WORK, nm + ".json"), "w"))
        print(nm, P.shape[:2], "wall %.0f s" % (time.time() - t0), flush=True)


def part_collect():
    out = {}
    for f in sorted(glob.glob(os.path.join(WORK, "*.json"))):
        d = json.load(open(f))
        rows = d["rows"]
        fail = [r for r in rows if r["err"] or not np.isfinite(r["wI"])]
        cmp_ = [r for r in rows if r["ratio"] is not None]
        dev = np.array([abs(r["ratio"] - 1) for r in cmp_])
        empty = [r for r in rows if r["tab_sign"] == 0 and np.isfinite(r["wI"])]
        bins = [1e-6, 1e-4, 1e-2, 0.1, 0.5]
        worst = sorted(cmp_, key=lambda r: -abs(r["ratio"] - 1))[:5]
        out[d["level"]] = dict(shape=d["shape"], points=len(rows), leaver_fail=len(fail), compared=len(cmp_), table_empty=len(empty),
                               sign_differs=int(sum(1 for r in cmp_ if r["ratio"] < 0)),
                               within={str(b): int((dev < b).sum()) for b in bins}, median_dev=float(np.median(dev)) if len(dev) else None,
                               max_dev=float(dev.max()) if len(dev) else None, secs_per_point=float(np.median([r["secs"] for r in rows])),
                               worst=[dict(alpha=r["alpha"], a=r["a"], ratio=r["ratio"]) for r in worst],
                               empty_leaver_abs_wI_max=max([abs(r["wI"]) for r in empty] or [0.0]),
                               fail_alpha_min=min([r["alpha"] for r in fail] or [None], key=lambda x: (x is None, x)))
        o = out[d["level"]]
        print(d["level"], o["shape"], "pts", o["points"], "fail", o["leaver_fail"], "cmp", o["compared"], "empty", o["table_empty"], "sign", o["sign_differs"],
              "within", o["within"], "median %.1e max %.1e" % (o["median_dev"], o["max_dev"]))
        for w in o["worst"]:
            print("    worst alpha %.4f a %.4f ratio %.6g" % (w["alpha"], w["a"], w["ratio"]))
    json.dump(out, open(os.path.join(OUT, "e49.json"), "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        part_run(int(sys.argv[2]), sys.argv[3].split(","))
    else:
        part_collect()
