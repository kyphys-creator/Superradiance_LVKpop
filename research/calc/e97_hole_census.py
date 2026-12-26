"""E97: 穴(単体版 share/chi_sr8 が値を返さない所)の全体像(2026-12-25)。直す設計を決める前の数え上げ。新しく解く履歴はない。

  ~/miniforge3/bin/python3 e97_hole_census.py plane     (1) 穴を、alpha の場所と規則で分ける。穴での両端の幅(model.bounds)も集める
  ~/miniforge3/bin/python3 e97_hole_census.py lines     (2) 表の跳びが (alpha, f) の面のどこにあるか(f の軸と alpha の軸)。図も描く
出力: out/e97_plane.json、out/e97_lines.json、out/e97_lines.pdf・.png
(1) の面と場合は E92 と同じ(mu = 1e-13〜1e-11 eV の 61 点、log10 f = 11.25〜20.5 の 75 点、質量 5 通り、年齢は share/ages の分位点 16 個、z = 0.3)。
alpha の場所の分け方(率のファイルの端 alpha = 0.37283 は、節 0.3490 と 0.3818 のあいだにある。E96):
  edge_cell   0.3490 < alpha < 0.3818(補間が端をまたぐ)
  edge_next   0.3190〜0.3490 と 0.3818〜0.4177(曲がりの指標は隣の区間にも効くので、端の影響がありうる)
  band_low    0.10〜0.21(E95 の準位の競争があった帯)
  above       alpha > 0.4177
  small       alpha < 0.10
  mid         0.21〜0.3190
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for d in ("chi_sr8", "ages"):
    sys.path.insert(0, os.path.join(HERE, "..", "..", "share", d))
from ages import AgeModel  # noqa: E402
from e90_flag_reasons import Diag  # noqa: E402

TAB = os.path.join(HERE, "..", "..", "share", "chi_sr8", "chi_sr8_tables.npz")
Z, K = 0.3, 16
MASSES = [10.0, 20.0, 30.0, 40.0, 60.0]
CASES = [("2G_chi0.69", 2, 0.69), ("1G_chi0.30", 1, 0.30), ("1G_chi0.90", 1, 0.90)]
MU = np.geomspace(1e-13, 1e-11, 61)
LF = np.linspace(11.25, 20.5, 75)
PLACES = [("edge_cell", 0.3490, 0.3818), ("edge_next_lo", 0.3190, 0.3490), ("edge_next_hi", 0.3818, 0.4177), ("band_low", 0.10, 0.21), ("above", 0.4177, 0.5001), ("small", 0.0, 0.10), ("mid", 0.21, 0.3190)]
RULES = ["3_out", "3_partial", "5_und", "5_sharp", "5_kink", "5_cliff"]
WIDTHS = [0.01, 0.03, 0.1, 0.2]


def place_of(a):
    for name, lo, hi in PLACES:
        if lo < a <= hi:
            return name
    return "other"


def plane():
    m = Diag(TAB)
    am = AgeModel()
    out = {}
    for name, gen, chi0 in CASES:
        T = np.asarray(am.nodes(gen, np.array([Z]), K=K))[0]
        Tg, Fg = np.meshgrid(T, 10.0 ** LF, indexing="ij")
        Tf, Ff = Tg.ravel(), Fg.ravel()
        tot = dict(n=0, flagged=0)
        by_place = {}
        by_rule = {r: 0 for r in RULES}
        widths = []                                     # 穴での両端の幅
        wplace = []
        for M in MASSES:
            for mu in MU:
                a = float(m.alpha(M, mu))
                if not (0.008 <= a <= 0.5):
                    continue
                n = len(Tf)
                Mv, cv, mv = np.full(n, M), np.full(n, chi0), np.full(n, mu)
                _, reg, r = m.reasons(Mv, cv, Tf, mv, Ff)
                lo, hi, _ = m.bounds(Mv, cv, Tf, mv, Ff)
                fl = reg > 1
                pl = place_of(a)
                d = by_place.setdefault(pl, dict(n=0, flagged=0, **{k: 0 for k in RULES}))
                d["n"] += n
                d["flagged"] += int(fl.sum())
                tot["n"] += n
                tot["flagged"] += int(fl.sum())
                for k in RULES:
                    c = int(r[k].sum())
                    d[k] += c
                    by_rule[k] += c
                f5 = reg == 5
                widths.append((hi - lo)[f5])
                wplace += [pl] * int(f5.sum())
        w = np.concatenate(widths)
        wplace = np.array(wplace)
        res = dict(ages_yr=[float(T[0]), float(np.median(T)), float(T[-1])], share_flagged=tot["flagged"] / tot["n"], n=tot["n"],
                   share_of_holes_by_place={k: v["flagged"] / tot["flagged"] for k, v in by_place.items()},
                   share_flagged_within_place={k: v["flagged"] / v["n"] for k, v in by_place.items()},
                   rules_within_place={k: {r: v[r] / max(v["flagged"], 1) for r in RULES} for k, v in by_place.items()},
                   share_of_holes_by_rule={k: v / tot["flagged"] for k, v in by_rule.items()},
                   flag5_width=dict(n=int(len(w)), median=float(np.median(w)), q90=float(np.quantile(w, 0.9)), **{"share_le_%g" % x: float(np.mean(w <= x)) for x in WIDTHS}),
                   flag5_width_by_place={p: dict(n=int((wplace == p).sum()), median=float(np.median(w[wplace == p])), **{"share_le_%g" % x: float(np.mean(w[wplace == p] <= x)) for x in WIDTHS})
                                         for p in sorted(set(wplace))})
        out[name] = res
        print(name, "flagged", round(res["share_flagged"], 4))
        print("   holes by place", {k: round(v, 3) for k, v in res["share_of_holes_by_place"].items()})
        print("   flagged within place", {k: round(v, 3) for k, v in res["share_flagged_within_place"].items()})
        print("   holes by rule", {k: round(v, 3) for k, v in res["share_of_holes_by_rule"].items()})
        print("   width", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res["flag5_width"].items()})
        for p, d in res["flag5_width_by_place"].items():
            print("      ", p, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items()})
    json.dump(out, open(os.path.join(HERE, "out", "e97_plane.json"), "w"), indent=1)


def lines():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    z = np.load(os.path.join(HERE, "out", "work", "reftab8_wm_20261218.npz"))
    A, LFn, S, P8 = z["A_NODES"], z["LF_NODES"], z["S_NODES_p1"], z["P8"]
    kf = np.flatnonzero(LFn >= 11.25)
    lf = LFn[kf]
    LT = z["LT_p1"][:, :, kf].astype(float)
    LT = np.where(np.isfinite(LT), LT, np.nan)
    la = np.log(A)

    def jumps(axis, js, im):
        """軸に沿った隣どうしの節の組ごとに、(0.3 dex を越える準位の数, その中央値, 準位の範囲)。傾向は前後 2 つずつの組の傾きの中央値。"""
        t = LT[:, js, :, im]                                   # [alpha, f, level]
        t = t if axis == 0 else np.swapaxes(t, 0, 1)           # 先頭の軸を調べる軸に
        x = la if axis == 0 else lf
        n = len(x)
        res = np.zeros((n - 1,) + t.shape[1:2], int)
        med = np.full(res.shape, np.nan)
        blo = np.full(res.shape, np.nan)
        bhi = np.full(res.shape, np.nan)
        dxs = np.diff(x)
        slope = (t[1:] - t[:-1]) / dxs.reshape((-1,) + (1,) * (t.ndim - 1))      # 節の組ごとの傾き
        for i in range(n - 1):
            nb = [k for k in (i - 2, i - 1, i + 1, i + 2) if 0 <= k < n - 1]
            with np.errstate(all="ignore"):
                trend = np.nanmedian(np.stack([slope[k] for k in nb]), axis=0)       # 傾向: 前後 2 つずつの組の傾きの中央値(1 つの跳びに引きずられない)
            J = (slope[i] - trend) * dxs[i]
            big = np.abs(np.nan_to_num(J, nan=0.0)) > 0.3
            res[i] = big.sum(-1)
            for j in np.flatnonzero(res[i] >= 30):
                med[i, j] = np.median(J[j][big[j]])
                w = np.flatnonzero(big[j])
                blo[i, j], bhi[i, j] = P8[w[0]], P8[w[-1]]
        return res, med, blo, bhi

    out = dict(alpha_nodes=[float(x) for x in A], log10f_nodes=[float(x) for x in lf], rule="0.3 dex を越える準位が 30 以上", sigma_nodes={})
    js_ref = int(np.argmin(np.abs(S - 0.771)))
    sets = {}
    for js in (int(np.argmin(np.abs(S - 0.15))), int(np.argmin(np.abs(S - 0.4))), js_ref, int(np.argmin(np.abs(S - 0.95)))):
        for im in (0, 1):
            rf, mf, lof, hif = jumps(1, js, im)               # f の軸: [f の組, alpha]
            ra, ma, loa, hia = jumps(0, js, im)               # alpha の軸: [alpha の組, f]
            cf = {(int(j), int(i)) for i, j in np.argwhere(rf >= 30)}       # (alpha の番号, f の組の番号)
            ca = {(int(i), int(j)) for i, j in np.argwhere(ra >= 30)}       # (alpha の組の番号, f の番号)
            sets[(js, im)] = (cf, ca)
            if im == 0:
                out["sigma_nodes"]["%.3f" % S[js]] = dict(n_f_jumps=len(cf), n_alpha_jumps=len(ca))
            if js == js_ref and im == 0:
                ref = (rf, mf, lof, hif, ra, ma, loa, hia, cf, ca)
    rf, mf, lof, hif, ra, ma, loa, hia, cf, ca = ref
    # sigma と M によらないか: 基準(sigma = 0.771、M の節 0)の組と、ほかの組の重なり(共通 / 合併)
    out["overlap_with_reference"] = {"sigma %.3f M%d" % (S[js], im): dict(f=len(sets[(js, im)][0] & cf) / max(len(sets[(js, im)][0] | cf), 1), alpha=len(sets[(js, im)][1] & ca) / max(len(sets[(js, im)][1] | ca), 1))
                                     for (js, im) in sets}
    # alpha の節ごとの、f の軸の跳び
    per_alpha = []
    for ia_ in range(len(A)):
        ks = np.flatnonzero(rf[:, ia_] >= 30)
        per_alpha.append(dict(alpha=float(A[ia_]), n=int(len(ks)), where=[[float(lf[k]), float(lf[k + 1]), float(mf[k, ia_]), float(lof[k, ia_]), float(hif[k, ia_])] for k in ks]))
    out["f_jumps_per_alpha_node"] = per_alpha
    per_pair = []
    for i in range(len(A) - 1):
        ks = np.flatnonzero(ra[i] >= 30)
        per_pair.append(dict(alpha=[float(A[i]), float(A[i + 1])], n=int(len(ks)), log10f=[float(lf[k]) for k in ks], median_dex=float(np.nanmedian(np.abs(ma[i][ks]))) if len(ks) else None))
    out["alpha_jumps_per_pair"] = per_pair
    bands = [(0.008, 0.10), (0.10, 0.21), (0.21, 0.30), (0.30, 0.40), (0.40, 0.51)]
    out["f_jumps_by_band"] = {"%g-%g" % b: dict(n=int(sum(p["n"] for p in per_alpha if b[0] <= p["alpha"] < b[1])), alpha_nodes=int(sum(1 for p in per_alpha if b[0] <= p["alpha"] < b[1])),
                                               median_dex=float(np.median([abs(w[2]) for p in per_alpha if b[0] <= p["alpha"] < b[1] for w in p["where"]] or [np.nan]))) for b in bands}
    out["alpha_jumps_by_pair_nonzero"] = {"%.4f-%.4f" % tuple(p["alpha"]): p["n"] for p in per_pair if p["n"]}
    json.dump(out, open(os.path.join(HERE, "out", "e97_lines.json"), "w"), indent=1)
    print("sigma nodes", out["sigma_nodes"])
    print("overlap", {k: (round(v["f"], 2), round(v["alpha"], 2)) for k, v in out["overlap_with_reference"].items()})
    print("f jumps by band", out["f_jumps_by_band"])
    print("alpha jumps by pair", out["alpha_jumps_by_pair_nonzero"])
    # 図: (alpha, log10 f) の面。f の軸の跳びは横線の印(節 alpha の上、f の組の中点)、alpha の軸の跳びは縦線の印
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(6.4, 3.6), constrained_layout=True)
    xs = [A[i] for i, k in cf]
    ys = [0.5 * (lf[k] + lf[k + 1]) for i, k in cf]
    ax.plot(xs, ys, "s", ms=3.2, color="#08306b", label="jump along f (between f nodes)")
    xs = [np.sqrt(A[i] * A[i + 1]) for i, k in ca]
    ys = [lf[k] for i, k in ca]
    ax.plot(xs, ys, "|", ms=7, mew=1.3, color="#b35806", label=r"jump along $\alpha$ (between $\alpha$ nodes)")
    ax.axvline(0.37283, color="0.5", lw=0.8, ls=":")
    ax.text(0.37283, 20.7, "edge of the rate files", fontsize=7, color="0.4", ha="center", va="bottom")
    ax.set_xscale("log")
    ax.set_xlim(0.03, 0.52)
    ax.set_xticks([0.03, 0.05, 0.1, 0.2, 0.3, 0.5]); ax.set_xticklabels(["0.03", "0.05", "0.1", "0.2", "0.3", "0.5"]); ax.minorticks_off()
    ax.set_ylim(11.0, 21.0)
    ax.set_xlabel(r"$\alpha$")
    ax.set_ylabel(r"$\log_{10} f$ (GeV)")
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, "out", "e97_lines." + ext), dpi=200)


if __name__ == "__main__":
    {"plane": plane, "lines": lines}[sys.argv[1]]()
