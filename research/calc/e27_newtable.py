"""E27 の窓の走査を、D18 の新しい表(out/reftab8.npz、8 準位と 10 準位の帯)でやり直す(2026-11-28、ユーザー「Redo E27」)。

e27_window_scan.py の走査・曲線・一つの f の当てはめを、そのまま新しい表で動かす。違うのは模型だけ:
  値   : reftab8.lookup8(節のあいだは表の引き方のまま)。
  印   : 表が有効な点は 0、有効でない点は 3。新しい表にはまだ印 4・5 の規則がない(D18 の手順 6)。
  有効でない点(節が途中までしか解けていない。DESIGN.md D21 の追記): 返す値は「有効な最後の年齢の値」(上の端。スピンは
         そこから上へは戻らない)。下の端は表のいちばん下の臨界(544)で、low_end が返す。走査は、失う側に悲観的な値として
         上の端、楽観的な値として下の端を使う(保つ側は逆)。目標 obs2(両側)の楽観的な側は、この幅が目標の幅と重なるかで数える。
  表の外: alpha < 0.008 は年齢のうちに何も起きない(211 の e-fold の時間が 4e8 年以上)ので chi0 のまま有効とする。
         alpha > 0.5 は値なし(印 3、上の端も下の端も chi0。単体版の走査と同じ扱い)。初期スピンが 544 の臨界より下は chi0 のまま有効。
出力は out/e27new/(単体版の走査の出力 out/e27*.json・npz は変えない)。
実行: cd research && ~/miniforge3/bin/python3 calc/e27_newtable.py [check|scan|summary|curves|match|match_ends|compare|plot] [並列数]
図(plot): out/e27new/e27_window.pdf・.png(2026-11-29。e27_curves.json・e27_match.json・e27_match_ends.json と、直接の解 out/e27_direct*.json から描く)
"""
import os
import sys
import time
import types
import warnings

import numpy as np

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e27_window_scan as E27  # noqa: E402
import reftab as R  # noqa: E402
import reftab8 as R8  # noqa: E402
import sr  # noqa: E402

TABLE = os.path.join(HERE, "out", "reftab8.npz")
OUT_NEW = os.path.join(HERE, "out", "e27new")
MARGIN = 10.0                      # lookup8 の既定(表を引くのは tau_valid / 10 まで)


class NewTable:
    """新しい表を、単体版(chi_sr.ChiSR)と同じ呼び方で引く。"""

    def __init__(self, path=TABLE, chunk=20000):
        self.tab = R8.load_table(path)
        self.chunk = chunk
        self.Ln = R.L_of_M(R8.M_NODES)

    @staticmethod
    def alpha(M, mu):
        return sr.alpha_of(np.asarray(M, float), np.asarray(mu, float))

    @staticmethod
    def chic(alpha, m):
        """臨界スピン(m = 1..4: 211・322・433・544)。臨界の表の外(alpha > 0.52)は端の値。"""
        return np.asarray(R8.crit(np.clip(np.asarray(alpha, float), 0.003, 0.52))[m - 1], float)

    def low_end(self, alpha):
        """有効でない点の下の端: 表のいちばん下の臨界(544)。"""
        return self.chic(alpha, 4)

    def tau_limit(self, a, chi0, f, M):
        """lookup8 が有効な最大の tau(= mu T)。重みのある角の節のうち、途中までの節の tau_valid / MARGIN の最小と
        TAU_MAX / MARGIN の小さい方。解いていない節か失敗の節に重みがあれば 0。表の範囲の外も 0。"""
        cs = R8.crit(a)
        w0 = R8.w_of_chi(chi0, cs)
        pp = R8.piece_of(w0)
        sig = w0 - pp
        lf = np.log10(f)
        lim = np.zeros(len(a))
        for p, t in self.tab.items():
            an, sn, lfn = t["a_nodes"], t["s_nodes"], t["lf_nodes"]
            q = np.flatnonzero((pp == p) & (a >= an[0]) & (a <= an[-1]) & (sig >= sn[0]) & (sig <= sn[-1])
                               & (M >= R8.M_NODES[0]) & (M <= R8.M_NODES[-1]) & (lf >= lfn[0] - 1e-12) & (lf <= lfn[-1] + 1e-12))
            if len(q) == 0:
                continue
            ia, ta = R._bracket(np.log(a[q]), np.log(an))
            js, ts = R._bracket(np.log(sig[q]), np.log(sn))
            kf, tf = R._bracket(np.clip(lf[q], lfn[0], lfn[-1]), lfn)
            il, tl = R._bracket(R.L_of_M(M[q]), self.Ln)
            lq = np.full(len(q), R8.TAU_MAX / MARGIN)
            for da in (0, 1):
                for ds in (0, 1):
                    for df in (0, 1):
                        wc = (ta if da else 1 - ta) * (ts if ds else 1 - ts) * (tf if df else 1 - tf)
                        for il_, wl in ((il, 1 - tl), (il + 1, tl)):
                            st = t["status"][ia + da, js + ds, kf + df, il_]
                            tv = t["tau_valid"][ia + da, js + ds, kf + df, il_].astype(float)
                            node = np.where(st == 0, np.inf, np.where(st == 1, tv / MARGIN, 0.0))
                            lq = np.where(wc * wl > 0, np.minimum(lq, node), lq)
            lim[q] = lq
        return lim, pp

    def _lookup(self, T, a, chi0, f, M, mu):
        c = np.empty(len(T))
        v = np.empty(len(T), bool)
        for i in range(0, len(T), self.chunk):
            s = slice(i, i + self.chunk)
            cc, vv, _, _, _ = R8.lookup8(self.tab, T[s], a[s], chi0[s], f[s], M[s], mu[s])
            c[s], v[s] = cc, vv
        return c, v

    def __call__(self, M, chi0, T, mu, f):
        M, chi0, T, mu, f = np.broadcast_arrays(*[np.asarray(x, float) for x in (M, chi0, T, mu, f)])
        shape = M.shape
        M, chi0, T, mu, f = (x.ravel() for x in (M, chi0, T, mu, f))
        a = self.alpha(M, mu)
        c = chi0.copy()
        r = np.full(len(T), 3)
        r[a < R8.A_NODES[0]] = 0                                   # 小さい alpha: 何も起きない
        q = np.flatnonzero((a >= R8.A_NODES[0]) & (a <= R8.A_NODES[-1]))
        if len(q):
            lim, pp = self.tau_limit(a[q], chi0[q], f[q], M[q])
            below = pp == -9                                       # 544 の臨界より下(w0 > 2 は chi0 > 0.995 で、ここでは使わない)
            cc, vv = self._lookup(T[q], a[q], chi0[q], f[q], M[q], mu[q])
            ok = vv & ~below
            c[q[ok]] = cc[ok]
            r[q[ok | below]] = 0
            bad = np.flatnonzero(~ok & ~below & (lim > 0))         # 有効でない点: 有効な最後の年齢の値
            if len(bad):
                Tl = lim[bad] / mu[q[bad]] * (1.0 - 1e-6)
                cu, vu = self._lookup(Tl, a[q[bad]], chi0[q[bad]], f[q[bad]], M[q[bad]], mu[q[bad]])
                c[q[bad]] = np.where(vu, cu, chi0[q[bad]])
        return c.reshape(shape), r.reshape(shape)


_MODEL = None


def install():
    """e27_window_scan の模型と出力の場所を、新しい表に差し替える。"""
    global _MODEL
    if _MODEL is None:
        _MODEL = NewTable()
    os.makedirs(OUT_NEW, exist_ok=True)
    E27.chi_sr = types.SimpleNamespace(ChiSR=lambda path: _MODEL)
    src = os.path.join(HERE, "out", "e22.json")                    # E22 の確かめ(summarize)が読む
    dst = os.path.join(OUT_NEW, "e22.json")
    if not os.path.exists(dst):
        import shutil
        shutil.copy(src, dst)
    E27.OUT = OUT_NEW
    return _MODEL


def check(n=200000, seed=27):
    """確かめ: (1) tau_limit が lookup8 の有効・無効と合う。(2) 有効でない点の上の端が、その点の chi0 以下で、有効な側から続く。"""
    m = install()
    rng = np.random.default_rng(seed)
    M = np.exp(rng.uniform(np.log(5), np.log(80), n)); mu = np.exp(rng.uniform(np.log(0.1e-12), np.log(4e-12), n))
    chi0 = rng.choice([0.7, 0.72, 0.78], n); lf = rng.uniform(9, 20.5, n); T = np.exp(rng.uniform(np.log(1e5), np.log(1.4e10), n))
    a = m.alpha(M, mu)
    q = (a >= R8.A_NODES[0]) & (a <= R8.A_NODES[-1])
    M, mu, chi0, lf, T, a = (x[q] for x in (M, mu, chi0, lf, T, a))
    f = 10.0 ** lf
    t0 = time.time()
    cc, vv = m._lookup(T, a, chi0, f, M, mu)
    dt = time.time() - t0
    lim, pp = m.tau_limit(a, chi0, f, M)
    pred = (mu * T <= lim) & (pp != -9)
    edge = np.abs(np.log(np.maximum(mu * T, 1e-300) / np.maximum(lim, 1e-300))) < 1e-9
    dis = (pred != vv) & ~edge
    c, r = m(M, chi0, T, mu, f)
    inv = r == 3
    print("points in the table's alpha range: %d; lookup8 %.0f points/s" % (len(T), len(T) / dt))
    print("valid by lookup8: %.4f; tau_limit agrees with lookup8 at all but %d points (finite-value failures: %d)" % (vv.mean(), dis.sum(), int((pred & ~vv).sum())))
    print("not valid: %.4f; of these with an upper end from a valid age: %.4f; upper end above chi0: %d; flags %s" % (
        inv.mean(), float(np.mean(c[inv] < chi0[inv] - 1e-12)) if inv.any() else 0.0, int(np.sum(c > chi0 + 1e-9)), dict(zip(*np.unique(r, return_counts=True)))))
    return int(dis.sum())


def compare():
    """単体版の走査(out/e27*.json・npz)と新しい表の走査(out/e27new/)を並べ、out/e27new/e27_compare.json に書く。"""
    import json
    old = {k: json.load(open(os.path.join(HERE, "out", f"e27{k}.json"))) for k in ("", "_match", "_curves")}
    new = {k: json.load(open(os.path.join(OUT_NEW, f"e27{k}.json"))) for k in ("", "_match", "_curves")}
    mo, mn = np.load(os.path.join(HERE, "out", "e27_maps.npz")), np.load(os.path.join(OUT_NEW, "e27_maps.npz"))
    res = {}
    # 1. E22 の窓(mu = 0.71e-12 eV、目標 crit + 0.05): 新しい表の W と E22(単体版)の W
    res["e22"] = {k: {"W_new": v["W"], "W_e22": v["W_e22"]} for k, v in new[""]["e22_check"].items()}
    # 2. 二つの mu での質量ごとの W(peak_0.78|old)
    for name in ("0.75e-12", "0.40e-12"):
        blk = {}
        for M in ("10", "15", "20", "25", "30", "40", "50", "60"):
            row = {}
            for tg in ("crit|0.05", "obs|0.15", "obs2|0.15", "obs2|0.05"):
                k = f"peak_0.78|old|{tg}"
                a, b = old[""][f"at_mu_{name}"][M][k], new[""][f"at_mu_{name}"][M][k]
                row[tg] = {"old": [a["W_pes"], a["W_opt"], a["log10_f"]], "new": [b["W_pes"], b["W_opt"], b["log10_f"]], "testable": [a["testable"], b["testable"]],
                           "no_value_share_new": b["flag3_1G"], "no_value_share_old": a["flag3_1G"]}
            blk[M] = row
        res[f"at_mu_{name}"] = blk
    # 3. 質量の全部(10-70 Msun の試験になる質量)についての W の最小が、いちばん大きい mu
    worst = {}
    for k in ("peak_0.78|old|obs|0.15", "peak_0.78|old|obs2|0.15", "peak_0.78|old|obs2|0.05", "peak_0.72|field|obs2|0.15", "wide_0.72|field|obs2|0.15", "agn_0.78|old|obs2|0.15"):
        row = {}
        for nm, d in (("old", old[""]), ("new", new[""])):
            xs = [x for x in d["worst_mass_per_mu"][k] if x]
            for b in ("pes", "opt"):
                best = max(xs, key=lambda x: x[f"W_min_{b}"])
                good = [x["mu"] for x in xs if x[f"W_min_{b}"] >= 0.5]
                row[f"{nm}_{b}"] = {"best_mu": best["mu"], "W_min": best[f"W_min_{b}"], "M_at_min": best["M_at_min"],
                                    "mu_range_W_min_ge_0.5": [min(good), max(good)] if good else None}
        worst[k] = row
    res["worst_mass"] = worst
    # 4. 一つの f での当てはめ(ずれ D)。有効でない点は上の端の値で数えている(失う側に悲観的)
    match = {}
    for case in ("T6.0e+09|heavy_20_43|peak_0.78", "T6.0e+09|all_10_43|peak_0.78", "T1.5e+09|heavy_20_43|peak_0.78", "T6.0e+09|heavy_20_43|peak_0.72", "T6.0e+09|heavy_20_43|wide_0.72"):
        if case in old["_match"]["cases"] and case in new["_match"]["cases"]:
            match[case] = {nm: {"best": d["_match"]["cases"][case]["best"], "mu_range": d["_match"]["cases"][case]["mu_range"]} for nm, d in (("old", old), ("new", new))}
    res["match"] = match
    # 5. 地図の全体: 試験になる点での W の差(peak_0.78|old、obs2|0.15)と、値のない点の割合
    k = "peak_0.78|old|obs2|0.15"
    ok = mo[f"testable|{k}"] & mn[f"testable|{k}"]
    d = mn[f"W_pes|{k}"] - mo[f"W_pes|{k}"]
    res["map_obs2_0.15"] = {"testable_points": int(ok.sum()), "W_pes_new_minus_old": {"median": float(np.median(d[ok])), "min": float(d[ok].min()), "max": float(d[ok].max()),
                            "share_abs_gt_0.2": float(np.mean(np.abs(d[ok]) > 0.2))},
                            "no_value_share_at_best_f": {"old_median": float(np.median(mo[f"flag3_1G|{k}"][ok])), "new_median": float(np.median(mn[f"flag3_1G|{k}"][ok])),
                                                         "new_share_gt_0.2": float(np.mean(mn[f"flag3_1G|{k}"][ok] > 0.2))}}
    with open(os.path.join(OUT_NEW, "e27_compare.json"), "w") as fo:
        json.dump(res, fo, indent=1)
    return res


def match_ends():
    """一つの f での当てはめ(e27_window_scan.run_match と同じ定義)を、有効でない点の両端で数え直す。
    D_up: 有効でない質量は上の端の値(run_match と同じ。失う側に悲観的)。D_valid: 有効な質量だけ。
    D_opt: 有効でない質量は、幅 [下の端, 上の端] と観測の曲線の距離(幅の中なら 0)。出力: out/e27new/e27_match_ends.json"""
    import json
    import ages
    m = install()
    mus = np.geomspace(0.1e-12, 1.0e-12, 41)
    lfs = np.round(np.arange(11.5, 14.0 + 1e-9, 0.05), 2)
    T2 = ages.AgeModel(**E27.TWO["peak"]).nodes(2, E27.Z2, E27.K_AGE)
    res = {"mu_eV": [float(x) for x in mus], "cases": {}}
    for c0 in (0.78, 0.72):
        ck, rk = m(E27.M2G, c0, T2[None, None, :], mus[:, None, None], 10.0 ** lfs[None, :, None])
        low2 = m.low_end(np.minimum(m.alpha(np.full(len(mus), E27.M2G), mus), 0.5))[:, None, None]
        keep = {"opt": np.mean(ck >= E27.KEEP, axis=2), "pes": np.mean(np.where(rk == 3, np.minimum(c0, low2), ck) >= E27.KEEP, axis=2)}
        for T in (1.5e9, 6e9):
            for rn, Mh in (("heavy_20_43", np.geomspace(20.0, 43.0, 24)), ("all_10_43", np.geomspace(10.0, 43.0, 40))):
                E, rE = m(Mh, E27.CHI1G, T, E27.MU_OBS, 10.0 ** E27.LF_FREE)
                c, r = m(Mh[None, None, :], E27.CHI1G, T, mus[:, None, None], 10.0 ** lfs[None, :, None])      # (mu, F, M)
                a = m.alpha(Mh[None, :], mus[:, None])
                low = np.where(a <= 0.5, m.low_end(np.minimum(a, 0.5)), 1.0)[:, None, :]
                inv = r == 3
                dev = np.abs(c - E[None, None, :])
                d_up = dev.max(axis=2)
                d_valid = np.where(inv, 0.0, dev).max(axis=2)
                lo = np.where(inv, np.minimum(c, low), c)
                d_opt = np.maximum(np.maximum(lo - E[None, None, :], E[None, None, :] - c), 0.0).max(axis=2)
                for kb in ("opt", "pes"):
                    out = {}
                    for nm, d in (("D_up", d_up), ("D_valid", d_valid), ("D_opt", d_opt)):
                        dd = np.where(keep[kb] >= 0.5, d, np.inf)
                        j = np.argmin(dd, axis=1)
                        best = dd[np.arange(len(mus)), j]
                        k = int(np.argmin(best))
                        rng = {str(t): ([float(mus[best <= t].min()), float(mus[best <= t].max())] if (best <= t).any() else None) for t in (0.05, 0.15)}
                        out[nm] = {"per_mu": [round(float(x), 4) if np.isfinite(x) else None for x in best], "lf": [float(lfs[i]) for i in j],
                                   "not_valid_masses_at_best_f": [int(inv[i, j[i]].sum()) for i in range(len(mus))],
                                   "best": {"mu": float(mus[k]), "D": round(float(best[k]), 3), "lf": float(lfs[j[k]]), "keep": round(float(keep[kb][k, j[k]]), 3),
                                            "not_valid_masses": int(inv[k, j[k]].sum()), "n_masses": len(Mh)}, "mu_range": rng}
                    res["cases"][f"T{T:.1e}|{rn}|peak_{c0}|keep_{kb}"] = out
        res[f"observed_curve_not_valid_points_peak_{c0}"] = int((rE == 3).sum())
    with open(os.path.join(OUT_NEW, "e27_match_ends.json"), "w") as fo:
        json.dump(res, fo)
    return res


def plot_new(path=None, keep_key="peak_0.78", T=6e9):
    """まとめの図(e27_window_scan.plot_main と同じ組み立て)を、新しい表の出力(out/e27new/)で描く(2026-11-29)。
    違い: (a)(b) 有効な値のない質量は、線を点線(有効な最後の年齢の値 = 上の端)にし、上の端と下の端(544 の臨界)のあいだを
    灰色で塗る。丸は運動論で直接解いた値(out/e27_direct*.json。単体版の図と同じ点)。(c) 主の場合(星団の目安・0.78・6 Gyr)は、
    有効でない質量を下の端まで許した D_opt から上の端で数えた D までの幅も塗る(e27_match_ends.json)。"""
    import json
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    INK, INK2, MUTED, GRID, NOTEST = E27.INK, E27.INK2, E27.MUTED, E27.GRID, E27.NOTEST
    path = path or os.path.join(OUT_NEW, "e27_window.pdf")
    cv = json.load(open(os.path.join(OUT_NEW, "e27_curves.json")))
    mt = json.load(open(os.path.join(OUT_NEW, "e27_match.json")))
    me = json.load(open(os.path.join(OUT_NEW, "e27_match_ends.json")))
    direct = {}
    for mu, fn in ((0.75e-12, "e27_direct.json"), (0.40e-12, "e27_direct_half.json")):
        dp = os.path.join(HERE, "out", fn)
        direct[f"{mu:.2e}"] = json.load(open(dp))["points"] if os.path.exists(dp) else []
    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2, "xtick.color": MUTED,
                         "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "pdf.fonttype": 42})
    fig, axs = plt.subplots(1, 3, figsize=(13.2, 4.75), constrained_layout=True, gridspec_kw=dict(width_ratios=[1, 1, 1.02]))
    M = np.array(cv["M"])
    ramp = {12.0: "#86b6ef", 12.5: "#3987e5", 13.0: "#0d366b"}                     # 一つの色相の濃淡(f が大きいほど濃い)
    obs = cv["observed"][f"T{T:.1e}"]
    assert not (np.array(obs["flag"]) == 3).any()                                  # 観測の曲線(自由場)は、新しい表ではどの質量も有効
    titles = {"7.50e-13": r"(a) boson mass $0.75\times10^{-12}$ eV", "4.00e-13": r"(b) boson mass $0.40\times10^{-12}$ eV (about half)"}
    band_label = {"7.50e-13": (28.8, 0.47), "4.00e-13": (54.5, 0.24)}
    for ax, (mk, d) in zip(axs[:2], cv["by_mu"].items()):
        ax.axhline(E27.CHI1G, color=MUTED, lw=0.7, ls=(0, (1, 2)))
        ax.text(5.3, E27.CHI1G + 0.012, "natal spin 0.7", fontsize=7.5, color=INK2)
        low = np.minimum(E27.CHI1G, NewTable.chic(np.minimum(np.array(d["alpha"]), 0.5), 4))    # 下の端: 544 の臨界
        nov, up, hs = np.zeros(len(M), bool), np.full(len(M), np.nan), []
        for lf in E27.LF_C:
            c = d["curves"][f"T{T:.1e}_lf{lf}"]
            chi, bad = np.array(c["chi"]), np.array(c["flag"]) == 3
            near = bad.copy()                                                      # 点線は、両隣の有効な点までつなぐ
            near[1:] |= bad[:-1]
            near[:-1] |= bad[1:]
            ax.plot(M, np.where(~bad, chi, np.nan), color=ramp[lf], lw=2.0, zorder=4)
            ax.plot(M, np.where(near, chi, np.nan), color=ramp[lf], lw=1.1, ls=(0, (1, 1.5)), zorder=4)
            up = np.fmax(up, np.where(bad, chi, np.nan))
            nov |= bad
            e = int(np.floor(lf))
            lab = (r"$f=10^{%d}$ GeV" % e) if lf == e else (r"$f=10^{%.1f}$ GeV" % lf)
            hs.append(Line2D([], [], color=ramp[lf], lw=2.0, label="%s:  GW241011 keeps %.0f%%" % (lab, 100 * d["keep"][keep_key][str(lf)])))
            for q in direct[mk]:                                                   # 直接解いた値(有効な年齢が T に届く点だけ)
                if q["gen"] == "1G" and q["log10_f"] == lf and q["n_valid"] and q["valid_to_yr"] >= 0.999 * T:
                    k = int(np.argmin(np.abs(np.array(q["ages_yr"]) - T)))
                    ax.plot([q["M"]], [q["chi"][k]], marker="o", ms=6.0, mfc=ramp[lf], mec="#fcfcfb", mew=1.1, ls="none", zorder=6)
        if nov.any():
            ax.fill_between(M, low, up, where=nov, color=NOTEST, lw=0, zorder=1)
            ax.text(*band_label[mk], "no valid\ntable value", fontsize=7, color=INK2, ha="center", va="center", zorder=5)
            hs.append(Patch(facecolor=NOTEST, edgecolor="none", label="no valid table value: spin is inside the grey band\n"
                                                                    "(dotted: value at the last valid age; lower edge: 544 critical spin)"))
        ax.plot(M, obs["chi"], color=INK, lw=1.3, ls=(0, (5, 3)), zorder=3)
        ax.set_xscale("log")
        ax.set_xticks([5, 10, 20, 30, 50, 80], ["5", "10", "20", "30", "50", "80"])
        ax.minorticks_off()
        ax.set_xlim(5, 80)
        ax.set_ylim(0, 0.82)
        ax.set_xlabel(r"first-generation BH mass [$M_\odot$]")
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=False, fontsize=7.5, handlelength=2.4, ncols=1)
        ax.set_title(titles[mk], fontsize=8.8, color=INK, loc="left")
    axs[0].set_ylabel("spin after %.0f Gyr (born at 0.7)" % (T / 1e9))
    axs[0].text(5.3, 0.105, "observed pile-up: free field\nat $0.75\\times10^{-12}$ eV (dashed)", fontsize=7.5, color=INK, va="top")
    axs[1].text(5.3, 0.105, "dots: solved directly with the\n8- or 10-level kinetics", fontsize=7.5, color=INK2, va="top")
    # (c) 一つの f で、20--43 Msun の全部が観測の曲線にどこまで近づけるか
    bx = axs[2]
    mus = np.array(mt["mu_eV"]) / 1e-12
    arr = lambda v: np.array([np.nan if x is None else x for x in v], float)        # noqa: E731
    bx.axhspan(0, 0.05, color="#dfe6ee", lw=0, zorder=0)
    bx.axhspan(0.05, 0.15, color="#eef2f6", lw=0, zorder=0)
    bx.text(0.103, 0.025, "within 0.05", fontsize=7.5, color=INK2, va="center")
    bx.text(0.103, 0.10, "within 0.15", fontsize=7.5, color=INK2, va="center")
    lines = [("T6.0e+09|heavy_20_43|peak_0.78", "#0d366b", "-", 2.0, "GW241011 about 50 Myr old, born at 0.78; BHs 6 Gyr old"),
             ("T1.5e+09|heavy_20_43|peak_0.72", "#3987e5", (0, (5, 2)), 2.0, "GW241011 about 50 Myr old, born at 0.72; BHs 1.5 Gyr old"),
             ("T6.0e+09|heavy_20_43|wide_0.72", "#86b6ef", (0, (1.2, 1.6)), 2.2, "GW241011 of any age (log-uniform), born at 0.72; BHs 6 Gyr old"),
             ("T6.0e+09|all_10_43|peak_0.78", INK2, (0, (6, 2, 1.2, 2)), 1.2, "first case, but counting BHs from 10 $M_\\odot$")]
    hc = []
    for key, col, ls, lw, lab in lines:
        bx.plot(mus, arr(mt["cases"][key]["dev"]), color=col, ls=ls, lw=lw, zorder=4)
        hc.append(Line2D([], [], color=col, ls=ls, lw=lw, label=lab))
    ends = me["cases"][lines[0][0] + "|keep_pes"]
    d_up, d_opt = arr(ends["D_up"]["per_mu"]), arr(ends["D_opt"]["per_mu"])
    assert np.nanmax(np.abs(d_up - arr(mt["cases"][lines[0][0]]["dev"]))) < 1e-9     # 上の端で数えた D は run_match の値と同じ
    bx.fill_between(mus, d_opt, d_up, color="#86b6ef", alpha=0.45, lw=0, zorder=3)
    hc.append(Patch(facecolor="#86b6ef", alpha=0.45, edgecolor="none", label="first case: range allowed by the masses with no valid table value"))
    for v, lab in ((0.75, "(a)"), (0.40, "(b)")):
        bx.axvline(v, color=MUTED, lw=0.7, ls=(0, (1, 2)))
        bx.text(v * 1.03, 0.485, lab, fontsize=7.5, color=INK2, va="top")
    bx.set_xscale("log")
    bx.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0], ["0.1", "0.2", "0.3", "0.4", "0.5", "0.75", "1"])
    bx.minorticks_off()
    bx.set_xlim(0.1, 1.0)
    bx.set_ylim(0, 0.5)
    bx.set_xlabel(r"boson mass [$10^{-12}$ eV]")
    bx.set_ylabel("largest distance from the pile-up, 20-43 $M_\\odot$")
    bx.grid(axis="y", color=GRID, lw=0.5)
    bx.set_axisbelow(True)
    for sp in ("top", "right"):
        bx.spines[sp].set_visible(False)
    bx.set_title("(c) one f for all: best f that keeps GW241011 (50%)", fontsize=8.8, color=INK, loc="left")
    bx.legend(handles=hc, loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=False, fontsize=7.2, handlelength=3.2, ncols=1)
    fig.suptitle("Window scan with the rebuilt table (8 levels; 10 levels for alpha = 0.119-0.203)", fontsize=9.5, color=INK, x=0.008, ha="left")
    fig.savefig(path)
    fig.savefig(os.path.splitext(path)[0] + ".png", dpi=170)
    return path


def main():
    part = sys.argv[1] if len(sys.argv) > 1 else "check"
    nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    if part == "check":
        check()
        return
    if part == "plot":                                             # 図だけ(表は読まない。出力のファイルから描く)
        print(plot_new())
        return
    install()
    if part == "one":                                              # 一つの mu だけ(時間とメモリの見積もり)
        import ages
        f = 10.0 ** E27.LF
        T1 = {n: ages.AgeModel(**kw).nodes(1, E27.Z1, E27.K_AGE) for n, kw in E27.ONE.items()}
        T2 = {n: ages.AgeModel(**kw).nodes(2, E27.Z2, E27.K_AGE) for n, kw in E27.TWO.items()}
        obs = {}
        for n1 in E27.ONE:
            cf, rf = _MODEL(E27.MS[:, None], E27.CHI1G, T1[n1][None, :], E27.MU_OBS, 10.0 ** E27.LF_FREE)
            obs[n1] = (cf, np.where(rf == 3, np.minimum(E27.CHI1G, E27._low(_MODEL, _MODEL.alpha(E27.MS, np.full(len(E27.MS), E27.MU_OBS)))[:, None]), cf))
        E27._G.update(model=_MODEL, f=f, T1=T1, T2=T2, obs=obs)
        t0 = time.time()
        o = E27._scan_mu(int(sys.argv[2]) if len(sys.argv) > 2 else 24)
        print("one mu (%.3ge-12 eV): %.0f s; flag-3 share of the 1G points: field %.3f, old %.3f" % (
            E27.MUS[o["i"]] / 1e-12, time.time() - t0, o["drop_flag"]["field"][..., 0].mean(), o["drop_flag"]["old"][..., 0].mean()))
    elif part == "scan":
        maps = E27.run_scan(nproc)
        res = E27.summarize(maps)
        print("E22 check (new table vs E22's W with the standalone): max |diff| =", res["e22_check_max_abs_diff"])
        E27._show(res)
    elif part == "summary":
        res = E27.summarize(dict(np.load(os.path.join(OUT_NEW, "e27_maps.npz"))))
        E27._show(res)
    elif part == "curves":
        E27.run_curves()
    elif part == "match":
        E27.run_match()
    elif part == "match_ends":
        res = match_ends()
        mus = np.array(res["mu_eV"]) / 1e-12
        for k, v in res["cases"].items():
            print(k)
            for nm in ("D_up", "D_valid", "D_opt"):
                b = v[nm]["best"]
                print("   %-8s best mu %.3f D %.3f lf %.2f keep %.2f (masses not valid %d/%d); D <= 0.05: %s; <= 0.15: %s; at mu 0.71: %s, 0.75: %s" % (
                    nm, b["mu"] / 1e-12, b["D"], b["lf"], b["keep"], b["not_valid_masses"], b["n_masses"],
                    None if v[nm]["mu_range"]["0.05"] is None else [round(x / 1e-12, 2) for x in v[nm]["mu_range"]["0.05"]],
                    None if v[nm]["mu_range"]["0.15"] is None else [round(x / 1e-12, 2) for x in v[nm]["mu_range"]["0.15"]],
                    v[nm]["per_mu"][int(np.argmin(np.abs(mus - 0.71)))], v[nm]["per_mu"][int(np.argmin(np.abs(mus - 0.75)))]))
    elif part == "compare":
        import json
        print(json.dumps(compare(), indent=1))


if __name__ == "__main__":
    main()
