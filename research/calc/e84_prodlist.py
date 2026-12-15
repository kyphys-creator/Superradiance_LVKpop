"""E84: 上限を細かくして解き直す節の一覧(本番)。

範囲: 区分 1、log10 f = 11.25〜13.25(f の番号 13〜21)で、手を入れた解き方で解いた節(wmprod5_full・6_full・7_full の solved_keys)。
並べ方: 元の計算時間の長い順に 8 節ずつを 1 本にまとめる(配列の 1 本が nodes[tid-1::ntask] を取るので、その形に並べ替える)。
同時に走れる本数が限られる(25 本)ので、1 本の時間 = いちばん重い節の時間 の合計を小さくするため。重い節を各本に散らすと約 4 倍かかる。
実行(research/calc から): ~/miniforge3/bin/python3 e84_prodlist.py  → out/work/wmprod8/build8_nodes.npy
"""
import glob
import os

import numpy as np

secs = {}
for d in ("wmprod5_full", "wmprod6_full", "wmprod7_full"):
    for f in sorted(glob.glob("out/work/%s/build8_0*.npz" % d)):
        z = np.load(f, allow_pickle=True)
        for i, k in enumerate(z["key"]):
            if int(z["status"][i]) == 0:
                secs[tuple(int(x) for x in k)] = float(z["secs"][i])
keys = [k for k in secs if k[0] == 1 and 13 <= k[3] <= 21]
keys.sort(key=lambda k: (-secs[k], k))
NT = -(-len(keys) // 8)
size = [len(range(t, len(keys), NT)) for t in range(NT)]
arr = np.zeros((len(keys), 5), dtype=np.int64)
n = 0
for t in range(NT):
    for j in range(size[t]):
        arr[j * NT + t] = keys[n]
        n += 1
assert n == len(keys) and len({tuple(x) for x in arr.tolist()}) == len(keys)
os.makedirs("out/work/wmprod8", exist_ok=True)
np.save("out/work/wmprod8/build8_nodes.npy", arr)
s = np.array([secs[tuple(x)] for x in arr.tolist()])
print('task-hours at x4.84 (cap 20 h): %.0f' % sum(np.minimum(s[t::NT] * 4.84, 72000).max() / 3600 for t in range(NT)))
print("nodes", len(keys), "tasks of 8:", -(-len(keys) // 8), "prod core-h %.0f" % (s.sum() / 3600),
      "f idx", arr[:, 3].min(), arr[:, 3].max(), "alpha idx", arr[:, 1].min(), arr[:, 1].max())
