"""E84: 手を入れた時間積分の節を、細かい跳びで解き直す見本の節の一覧を作る(E83 の続き)。

  wmchk_tight(55 節、跳びと歩みの上限 1/10): A 縮尺則で検算できない範囲から 40(区分 1 で log10 f >= 13.5 を 16、区分 0 を 18、
      区分 -1 を 6)、B 検算できる範囲(区分 1、alpha の番号 31-37、log10 f <= 13.25)から 12、C E83 で手元で解いた 3 節。
  wmchk_tighter(20 節、上限 1/30): B の 12 と、A のうち本番の計算時間が 1 時間未満の 8。
選び方は乱数(種 2026121384)。B と wmchk_tighter の A の分は、本番の計算時間が 1 時間未満の節から選ぶ(1/30 で上限を越えないように)。
実行(research/calc から): ~/miniforge3/bin/python3 e84_sample.py  → out/work/wmchk_tight/・wmchk_tighter/ の build8_nodes.npy
"""
import glob
import os

import numpy as np

SEED = 2026121384
E83_NODES = [(1, 36, 0, 20, 0), (1, 36, 4, 19, 0), (1, 33, 16, 20, 0)]


def main():
    secs = {}
    for d in ("wmprod5", "wmprod6", "wmprod7"):
        for f in sorted(glob.glob("out/work/%s/build8_0*.npz" % d)):
            with np.load(f, allow_pickle=True) as z:
                for k, s, t in zip(z["key"], z["status"], z["secs"]):
                    if int(s) == 0:
                        secs[tuple(int(x) for x in k)] = float(t)
    mod = set()
    for d in ("wmprod5_full", "wmprod6_full", "wmprod7_full"):
        mod |= {tuple(int(x) for x in k) for k in np.load("out/work/%s/solved_keys.npy" % d)}
    assert mod == set(secs)
    rng = np.random.default_rng(SEED)

    def pick(pool, n):
        pool = sorted(pool)
        return [pool[i] for i in rng.choice(len(pool), n, replace=False)]

    a1 = pick([k for k in mod if k[0] == 1 and k[3] >= 22], 16)
    a0 = pick([k for k in mod if k[0] == 0], 18)
    am = pick([k for k in mod if k[0] == -1], 6)
    b = pick([k for k in mod if k[0] == 1 and 31 <= k[1] <= 37 and 13 <= k[3] <= 21 and secs[k] < 3600 and k not in E83_NODES], 12)
    a = a1 + a0 + am
    a_fast = pick([k for k in a if secs[k] < 3600], 8)
    for name, nodes in (("wmchk_tight", a + b + E83_NODES), ("wmchk_tighter", b + a_fast)):
        assert len(nodes) == len(set(nodes))
        os.makedirs("out/work/" + name, exist_ok=True)
        np.save("out/work/%s/build8_nodes.npy" % name, np.array(nodes, int))
        s = np.array([secs[k] for k in nodes])
        print("%s: %d nodes; production time: sum %.1f h, median %.0f s, max %.1f h; pieces %s"
              % (name, len(nodes), s.sum() / 3600, np.median(s), s.max() / 3600,
                 {p: sum(1 for k in nodes if k[0] == p) for p in (1, 0, -1)}))


if __name__ == "__main__":
    main()
