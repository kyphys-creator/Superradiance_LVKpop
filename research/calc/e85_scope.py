"""E85: 解き直す範囲の見積もり。ジョブ 5135330 で解けた節のうち、準定常の近道(qss step)を 1 回でも使った節の数と計算時間を alpha idx ごとに数える。
実行(research/calc から): ~/miniforge3/bin/python3 e85_scope.py"""
import os
import numpy as np
import e84_compare as C
t = C.load("wmprod8"); rows = {}; nolog = 0
for k, r in t.items():
    if r["status"] != 0: continue
    fn = "out/work/wmprod8/logs/p1_a%d_s%d_f%d_m%d.log" % k[1:]
    if not os.path.isfile(fn): nolog += 1; continue
    q = "qss step" in open(fn, errors="replace").read()
    rows.setdefault(k[1], []).append((q, r["secs"] / 3600))
print("no log", nolog)
def line(nm, a):
    s = np.array([x[1] for x in a if x[0]])
    print(nm, "solved %d  with qss %d  core-h(qss) %.0f  nodes >2h %d >4h %d >6h %d; core-h capped at 6h %.0f" % (len(a), len(s), s.sum(), (s > 2).sum(), (s > 4).sum(), (s > 6).sum(), np.minimum(s, 6).sum()))
for ia in sorted(rows): line("a idx %d" % ia, rows[ia])
line("36-42", sum((rows[i] for i in range(36, 43)), [])); line("33-42", sum((rows[i] for i in range(33, 43)), []))
