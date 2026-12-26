"""E85 の表から、論文の補足資料に要る数を出す(2026-12-25)。渡す範囲(log10 f >= 11.25)だけを数える。

  ~/miniforge3/bin/python3 e85_paper_numbers.py
入力は out/work/reftab8_wm_20261218.npz(git に入れない)。出力は out/e85_paper_numbers.json。
"""
import json

import numpy as np

TAB = "out/work/reftab8_wm_20261218.npz"
LF_MIN = 11.25


def rng(x):
    return [float(np.min(x)), float(np.max(x))] if len(x) else None


def main():
    z = np.load(TAB, allow_pickle=False)
    A, LF = z["A_NODES"], z["LF_NODES"]
    keep = LF >= LF_MIN - 1e-9
    out = dict(table=TAB, LF_MIN=LF_MIN, n_alpha=len(A), n_lf=int(keep.sum()), pieces={})
    tot = dict(tabulated=0, complete=0, partial=0, undetermined=0)
    for p in ("p1", "p0", "m1", "m2"):
        st = z["status_" + p][:, :, keep, :]
        und = z["und_" + p][:, :, keep, :] if "und_" + p in z.files else np.zeros(st.shape, bool)
        tab = st >= 0
        part = st == 1
        d = dict(tabulated=int(tab.sum()), partial=int(part.sum()), undetermined=int((und & tab).sum()), complete=int((tab & ~part & ~und).sum()))
        for name, m in (("partial", part), ("undetermined", und & tab)):
            ia, is_, il, im = np.nonzero(m)
            d[name + "_alpha"] = rng(A[ia]); d[name + "_log10f"] = rng(LF[keep][il])
            d[name + "_by_alpha"] = {"%.4f" % A[i]: int(c) for i, c in zip(*np.unique(ia, return_counts=True))}
            d[name + "_by_M_index"] = {int(i): int(c) for i, c in zip(*np.unique(im, return_counts=True))}
        d["tabulated_alpha_min"] = float(A[np.nonzero(tab)[0]].min()) if tab.any() else None
        out["pieces"][p] = d
        for k in tot:
            tot[k] += d[k]
    out["total"] = tot
    out["complete_share"] = tot["complete"] / tot["tabulated"]
    json.dump(out, open("out/e85_paper_numbers.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
