"""E85: QSS なし(平均化の跳びだけ)で解き直す節の一覧(本番、名前 wmprod9)。

範囲: ジョブ 5135330(wmprod8)で解けた節のうち、alpha idx 36〜42 で、準定常の近道(記録に qss step)を 1 回でも使った節。
並べ方は e84_prodlist.py と同じ(wmprod8 での計算時間の長い順に 8 節ずつを 1 本に)。
実行(research/calc から): ~/miniforge3/bin/python3 e85_prodlist.py  → out/work/wmprod9/build8_nodes.npy
"""
import os

import numpy as np

import e84_compare as C

t = C.load("wmprod8")
secs = {}
for k, r in t.items():
    if r["status"] == 0 and 36 <= k[1] <= 42:
        if "qss step" in open("out/work/wmprod8/logs/p1_a%d_s%d_f%d_m%d.log" % k[1:], errors="replace").read():
            secs[k] = float(r["secs"])
keys = sorted(secs, key=lambda k: (-secs[k], k))
NT = -(-len(keys) // 8)
size = [len(range(i, len(keys), NT)) for i in range(NT)]
arr = np.zeros((len(keys), 5), dtype=np.int64)
n = 0
for i in range(NT):
    for j in range(size[i]):
        arr[j * NT + i] = keys[n]
        n += 1
assert n == len(keys) and len({tuple(x) for x in arr.tolist()}) == len(keys)
os.makedirs("out/work/wmprod9", exist_ok=True)
np.save("out/work/wmprod9/build8_nodes.npy", arr)
s = np.array([secs[tuple(x)] for x in arr.tolist()])
print("nodes", len(keys), "tasks of 8:", NT, "wmprod8 core-h %.0f" % (s.sum() / 3600), "f idx", arr[:, 3].min(), arr[:, 3].max(), "alpha idx", arr[:, 1].min(), arr[:, 1].max(), "p", set(arr[:, 0]))
print("task-hours if same speed (cap 6 h): %.0f" % sum(np.minimum(s[i::NT], 21600).max() / 3600 for i in range(NT)))
print("first task", arr[0::NT].tolist()[:3], [round(x) for x in s[0::NT]])
