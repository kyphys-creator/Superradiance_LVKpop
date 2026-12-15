"""E82: 本番の結果のフォルダから、終わりまで解けた節(status 0)だけを抜き出したフォルダを作る(表に束ねる前の段)。
途中までの節は入れない。節の一覧 solved_keys.npy も書く。
実行(research/calc から): ~/miniforge3/bin/python3 e82_full.py <もとのフォルダ> <作るフォルダ>
"""
import glob
import os
import sys

import numpy as np

PER_NODE = ("levels_node", "key", "LT", "RZ", "env", "status", "tau_valid", "secs", "nfev", "njump", "nbh", "reason", "chi0")


def main(src, dst):
    os.makedirs(dst, exist_ok=True)
    for f in glob.glob(os.path.join(dst, "build8_0*.npz")):
        os.remove(f)
    keys, n_all = [], 0
    for f in sorted(glob.glob(os.path.join(src, "build8_0*.npz"))):
        with np.load(f, allow_pickle=True) as z:
            d = {k: z[k] for k in z.files}
        n = len(d["key"])
        n_all += n
        m = d["status"] == 0
        if not m.any():
            continue
        for k in d:
            if k in PER_NODE and getattr(d[k], "shape", ()) and d[k].shape[0] == n:
                d[k] = d[k][m]
        np.savez_compressed(os.path.join(dst, os.path.basename(f)), **d)
        keys += [tuple(int(x) for x in k) for k in d["key"]]
    assert len(keys) == len(set(keys))
    np.save(os.path.join(dst, "solved_keys.npy"), np.array(keys, int))
    print("records %d, solved %d (unique), files %d" % (n_all, len(keys), len(glob.glob(os.path.join(dst, "build8_0*.npz")))))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
