"""E87: 「2 つの経路」に当たる節の組を、表から数える(2026-12-25)。渡す範囲(log10 f >= 11.25)、区分 1(211 の臨界より上で生まれた BH)。

見る量は、2 段目の真ん中(b = 1.5)に届く時刻 log10 tau。質量 M は雲の初めの占有を通してしか効かないので、同じ (alpha, chi0, f) で
M の 2 節の時刻はほぼ同じになる。THR dex より違う組を「別の経路に乗った組」と数える(E82 の走り書きの数え方と同じ)。
未確定の節と、途中の年齢までの節を含む組は数えない。f の隣どうしの比べは、経路の中でも時刻の動き方が f で変わるので、ここでは数えない。
  ~/miniforge3/bin/python3 e87_two_routes.py
入力は out/work/reftab8_wm_20261218.npz(git に入れない)。出力は out/e87_two_routes.json。
"""
import json

import numpy as np

TAB = "out/work/reftab8_wm_20261218.npz"
LF_MIN, B, THR = 11.25, 1.5, 0.3
ISLAND = dict(alpha=(0.15, 0.19), log10f=(14.25, 15.5))     # E82 で見つけた島の箱


def main():
    z = np.load(TAB, allow_pickle=False)
    A, LF0 = z["A_NODES"], z["LF_NODES"]
    keep = LF0 >= LF_MIN - 1e-9
    LF = LF0[keep]
    ib = int(np.argmin(abs(z["P8"] - B)))
    lt = z["LT_p1"][..., ib][:, :, keep, :].astype(float)              # [alpha, chi0, f, M]
    good = (z["status_p1"][:, :, keep, :] == 0) & ~z["und_p1"][:, :, keep, :] & np.isfinite(lt)
    both = good[..., 0] & good[..., 1]
    d = np.where(both, np.abs(lt[..., 1] - lt[..., 0]), np.nan)
    m = d > THR
    ia, js, kf = np.nonzero(m)
    isl = (A[ia] > ISLAND["alpha"][0]) & (A[ia] < ISLAND["alpha"][1]) & (LF[kf] >= ISLAND["log10f"][0]) & (LF[kf] <= ISLAND["log10f"][1])
    box = (A > ISLAND["alpha"][0]) & (A < ISLAND["alpha"][1])
    fbox = (LF >= ISLAND["log10f"][0]) & (LF <= ISLAND["log10f"][1])
    n_box = int(both[box][:, :, fbox].sum())
    out = dict(table=TAB, LF_MIN=LF_MIN, level_b=float(z["P8"][ib]), threshold_dex=THR,
               n_pairs=int(both.sum()), n_differ=int(m.sum()), share=float(m.sum() / both.sum()), n_differ_1dex=int((d > 1).sum()),
               dex_median=float(np.median(d[m])), dex_range=[float(d[m].min()), float(d[m].max())], factor_median=float(10 ** np.median(d[m])),
               island=dict(ISLAND, alpha_nodes=[float(a) for a in A[box]], n_pairs=n_box, n_differ=int(isl.sum()), share=float(isl.sum() / n_box),
                           dex_median=float(np.median(d[m][isl])), factor_median=float(10 ** np.median(d[m][isl]))),
               by_alpha={"%.3f" % A[i]: int(c) for i, c in zip(*np.unique(ia, return_counts=True))},
               by_log10f={"%.2f" % LF[k]: int(c) for k, c in zip(*np.unique(kf, return_counts=True))})
    json.dump(out, open("out/e87_two_routes.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
