"""E93: 印 5(段差の時刻が節のあいだで大きく曲がる)が、節を足せば減る種類かを、いまの表だけで調べる(2026-12-25)。

  ~/miniforge3/bin/python3 e93_curvature_scaling.py
表の「曲がりの指標」は、各軸(alpha、生まれたスピンの座標 sigma、f)で、節の log10(段差の時刻) が両隣を結ぶ直線からずれる量 [dex]。
これを、いまの間隔 h(両隣)と、2 倍の間隔 2h(2 つ隣どうし)で測って比べる。
  なめらかな曲がり: ずれは h^2 に比例するので、比(2h のずれ / h のずれ)は 4 に近い。節を足せば 1/4 ずつ減る。
  跳び(経路の切り替わり): ずれは跳びの大きさで決まり、間隔によらない。比は 1 に近い。節を足しても、ずれは減らない(跳びのある区間が狭くなるだけ)。
入力: out/work/reftab8_wm_20261218.npz(git に入れない表)。出力: out/e93_curvature_scaling.json。新しく解く履歴はない。
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TAB = os.path.join(HERE, "out", "work", "reftab8_wm_20261218.npz")
THETA_K = 0.05          # 単体版のもとの規則の閾値 [dex]
K2 = 0.3                # 早める規則の閾値 [dex]
BANDS = [(0.008, 0.10), (0.10, 0.21), (0.21, 0.30), (0.30, 0.40), (0.40, 0.51)]


def dev_axis(lt, x, ax, step):
    """軸 ax で、節 i の値が、i-step と i+step を結ぶ直線からずれる量。両側がない節は nan。"""
    n = lt.shape[ax]
    out = np.full(lt.shape, np.nan)
    if n < 2 * step + 1:
        return out
    sl = lambda a, b: tuple([slice(None)] * ax + [slice(a, b)])
    t1, t2, t3 = lt[sl(0, n - 2 * step)], lt[sl(step, n - step)], lt[sl(2 * step, n)]
    shape = [1] * lt.ndim
    shape[ax] = n - 2 * step
    x1, x2, x3 = (np.asarray(x[a:b]).reshape(shape) for a, b in ((0, n - 2 * step), (step, n - step), (2 * step, n)))
    out[sl(step, n - step)] = np.abs(t2 - (t1 + (t3 - t1) * (x2 - x1) / (x3 - x1)))
    return out


def main():
    z = np.load(TAB)
    LF = z["LF_NODES"]
    keep = LF >= 11.25
    out = dict(theta_k=THETA_K, k2=K2, pieces={})
    for piece in ("p1", "p0"):
        A = z["A_NODES"] if "A_NODES_" + piece not in z.files else z["A_NODES_" + piece]
        S = z["S_NODES_" + piece]
        LT = z["LT_" + piece][:, :, keep].astype(float)
        A = A[:LT.shape[0]]
        lt = np.where(np.isfinite(LT), LT, np.nan)
        axes = [("alpha", np.log(A)), ("sigma", np.log(S)), ("f", LF[keep])]
        d1 = [dev_axis(lt, x, ax, 1) for ax, (_, x) in enumerate(axes)]
        d2 = [dev_axis(lt, x, ax, 2) for ax, (_, x) in enumerate(axes)]
        res = {}
        for lo, hi in BANDS:
            ia = (A >= lo) & (A < hi)
            if not ia.any():
                continue
            r = dict(n_alpha_nodes=int(ia.sum()))
            D1 = [d[ia] for d in d1]
            D2 = [d[ia] for d in d2]
            stack = np.stack([np.nan_to_num(d, nan=0.0) for d in D1])
            mx = stack.max(0)
            fin = np.isfinite(lt[ia])
            r["share_entries_gt_theta_k"] = float(np.mean(mx[fin] > THETA_K))
            r["share_entries_gt_k2"] = float(np.mean(mx[fin] > K2))
            big = fin & (mx > K2)
            arg = stack.argmax(0)
            for ax, (name, _) in enumerate(axes):
                a = dict(share_gt_theta_k=float(np.mean(np.nan_to_num(D1[ax], nan=0.0)[fin] > THETA_K)),
                         share_gt_k2=float(np.mean(np.nan_to_num(D1[ax], nan=0.0)[fin] > K2)),
                         share_of_big_where_largest=float(np.mean(arg[big] == ax)) if big.any() else None)
                for thr, tag in ((THETA_K, "theta_k"), (K2, "k2")):
                    sel = fin & (np.nan_to_num(D1[ax], nan=0.0) > thr) & np.isfinite(D2[ax])
                    if sel.sum() >= 20:
                        ratio = D2[ax][sel] / D1[ax][sel]
                        a["ratio_" + tag] = dict(n=int(sel.sum()), median=float(np.median(ratio)), share_lt_2=float(np.mean(ratio < 2)),
                                                 share_ge_3=float(np.mean(ratio >= 3)),
                                                 share_still_gt_after_halving=float(np.mean(D1[ax][sel] / np.maximum(ratio, 1.0) > thr)))
                r[name] = a
            res["%.3g-%.3g" % (lo, hi)] = r
        out["pieces"][piece] = res
        print(piece)
        for b, r in res.items():
            print(" ", b, "n_alpha", r["n_alpha_nodes"], "gt theta_k", round(r["share_entries_gt_theta_k"], 3), "gt k2", round(r["share_entries_gt_k2"], 3))
            for name in ("alpha", "sigma", "f"):
                a = r[name]
                print("     ", name, round(a["share_gt_theta_k"], 3), round(a["share_gt_k2"], 3), "largest", None if a["share_of_big_where_largest"] is None else round(a["share_of_big_where_largest"], 2),
                      {k: {kk: round(vv, 2) for kk, vv in v.items()} for k, v in a.items() if k.startswith("ratio")})
    json.dump(out, open(os.path.join(HERE, "out", "e93_curvature_scaling.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
