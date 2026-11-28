"""BH の収支の確かめ(kinn の bh_check、DESIGN.md D20 の追記)を入れた解き手で解き直した節を、元の解き手の結果と節ごとに比べる。

Hoffman2 の fixtest(費用の見積もり cost8 の 1,900 節を、直した kinn・同じ上限 2e7 で解き直したもの)を、cost8 の結果と比べる:
確かめが働いた節の割合、働かなかった節が前と同じか、働いた節の χ(τ) の変わり方(時刻 2% を許す、表で使う範囲 τ ≤ tau_valid/10)、
χ > χ0 になる節(物理ではありえない)、有効な範囲が縮んだ節、計算の時間。区分と、区分 -1 の強い自己相互作用の範囲に分けて数える。
使い方: python3 calc/e25_fixcheck.py <直した解き手の結果の場所(build8_*.npz)> [元の結果の場所(cost8_*.npz)]
"""
import glob
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
warnings.simplefilter("ignore")
import reftab8 as R8  # noqa: E402

G = R8.G_LT


def load(pattern):
    d = {}
    for f in sorted(glob.glob(pattern)):
        if not f.endswith(".tmp.npz"):
            d.update(R8._unpack(f))
    return d


def chi_curve(r, p, sig, cs, lq):
    L = r["LT"]
    cnt = np.sum(L[None, :] <= lq[:, None], axis=1)
    b = R8.P8[np.maximum(cnt - 1, 0)]
    return np.asarray(R8.chi_of_w(R8.w_of_b(b, p, sig), cs), float)


def spin_up(r, p, sig, cs):
    """χ が χ0 を越える最大(包絡 env と戻り RZ から b = env - RZ < 0)。"""
    L = r["LT"]
    cnt = np.sum(L[None, :] <= G[:, None], axis=1)
    env = R8.P8[np.maximum(cnt - 1, 0)]
    bm = (env - np.nan_to_num(r["RZ"].astype(float), nan=0.0)).min()
    if bm >= 0:
        return 0.0
    return max(0.0, float(R8.chi_of_w(R8.w_of_b(bm, p, sig), cs)) - float(R8.chi_of_w(p + sig, cs)))


def compare(new_dir, old_dir):
    new = load(os.path.join(new_dir, "build8_*.npz"))
    old = load(os.path.join(old_dir, "cost8_*.npz"))
    rows = []
    for k, rn in new.items():
        ro = old.get(k)
        if ro is None:
            continue
        p, ia, js, kf, il = k
        a, sig, f, M, cs, chi0 = R8.node_params(*k)
        fired = sum(x.get("nbh", 0) for x in rn["runs"]) > 0
        same = (np.array_equal(rn["LT"], ro["LT"], equal_nan=True) and np.array_equal(rn["RZ"], ro["RZ"], equal_nan=True)
                and rn["status"] == ro["status"] and rn["tau_valid"] == ro["tau_valid"])
        lim = np.log10(min(rn["tau_valid"], ro["tau_valid"]) / 10.0)
        lq = np.arange(-6.0, lim + 1e-9, 0.005)
        d = 0.0
        if len(lq) > 1 and not same:
            cn, co = chi_curve(rn, p, sig, cs, lq), chi_curve(ro, p, sig, cs, lq)
            sh = int(round(np.log10(1.02) / 0.005)) + 1
            dd = np.full(len(lq), np.inf)
            for s in range(-sh, sh + 1):
                x = np.roll(co, s)
                if s > 0:
                    x[:s] = co[0]
                if s < 0:
                    x[s:] = co[-1]
                dd = np.minimum(dd, np.abs(cn - x))
            d = float(dd.max())
        rows.append(dict(k=k, p=p, a=a, lf=float(R8.LF_NODES[kf]), M=M, fired=fired, nbh=[x.get("nbh", 0) for x in rn["runs"]],
                         same=same, d=d, up_new=spin_up(rn, p, sig, cs), up_old=spin_up(ro, p, sig, cs),
                         st=(rn["status"], ro["status"]), tv=(rn["tau_valid"], ro["tau_valid"]), secs=(rn["secs"], ro["secs"]),
                         reason=(rn["reason"], ro["reason"])))
    return rows, len(new), len(old)


def report(rows, n_new, n_old):
    print(f"compared {len(rows)} nodes (new {n_new}, old {n_old})")

    def summ(name, sel):
        s = [r for r in rows if sel(r)]
        if not s:
            print(f"  {name}: 0")
            return
        fired = [r for r in s if r["fired"]]
        uf = [r for r in s if not r["fired"]]
        print(f"  {name}: {len(s)} nodes; check fired {len(fired)} ({len(fired) / len(s):.1%}); unfired identical "
              f"{sum(r['same'] for r in uf)}/{len(uf)} (max dchi among unfired {max([r['d'] for r in uf], default=0):.4f}); "
              f"fired: dchi > 0.03 in {sum(r['d'] > 0.03 for r in fired)}, max {max([r['d'] for r in fired], default=0):.3f}; "
              f"spin-up>1e-3 old {sum(r['up_old'] > 1e-3 for r in s)} new {sum(r['up_new'] > 1e-3 for r in s)}; "
              f"tau_valid shrank (new < old/2) {sum(r['tv'][0] < 0.5 * r['tv'][1] for r in s)}; "
              f"core-h new {sum(r['secs'][0] for r in s) / 3600:.1f} old {sum(r['secs'][1] for r in s) / 3600:.1f}")
    for p in R8.PIECES:
        summ(f"piece {p}", lambda r, p=p: r["p"] == p)
    strong = lambda r: r["p"] == -1 and r["a"] >= 0.18 and r["lf"] <= 14.5   # noqa: E731
    summ("piece -1, alpha>=0.18, lf<=14.5", strong)
    summ("piece -1 other", lambda r: r["p"] == -1 and not strong(r))
    print("largest changes:")
    for r in sorted(rows, key=lambda r: -r["d"])[:12]:
        print(f"  {r['k']} alpha {r['a']:.3f} lf {r['lf']:.2f} M {r['M']:.0f}: dchi {r['d']:.3f} fired {r['fired']} nbh {r['nbh']} "
              f"up old {r['up_old']:.3f} new {r['up_new']:.3f} status {r['st']} tau_valid {r['tv'][0]:.3g}/{r['tv'][1]:.3g} "
              f"reason {r['reason']} secs {r['secs'][0]:.0f}/{r['secs'][1]:.0f}")
    print("tau_valid shrank:")
    for r in [r for r in rows if r["tv"][0] < 0.5 * r["tv"][1]]:
        print(f"  {r['k']} alpha {r['a']:.3f} lf {r['lf']:.2f} M {r['M']:.0f}: tau_valid {r['tv'][0]:.3g} (old {r['tv'][1]:.3g}) "
              f"status {r['st']} reason {r['reason']} nbh {r['nbh']} up old {r['up_old']:.3f}")
    lf = np.array([r["lf"] for r in rows])
    fr = np.array([r["fired"] for r in rows])
    print("fired per lf decade (decade, fired, nodes):", [(d, int(fr[(lf >= d) & (lf < d + 1)].sum()), int(((lf >= d) & (lf < d + 1)).sum()))
                                                    for d in range(8, 21)])


if __name__ == "__main__":
    new_dir = os.path.abspath(sys.argv[1])
    old_dir = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else os.path.join(HERE, "out", "work", "h2_cost8")
    os.chdir(HERE)
    rows, nn, no = compare(new_dir, old_dir)
    report(rows, nn, no)
