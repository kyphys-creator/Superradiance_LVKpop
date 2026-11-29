"""D18 の新しい値の表 out/reftab8.npz をヒートマップにして、1 つの PDF にまとめる(見るための図。ノートの図ではない)。

ページ:
  1. 目次と、表の座標・注意
  2-5. 区分ごと(1・0・-1・-2)、(alpha, log10 f) の面: 次の臨界に着く時刻(b = 1)、その次の臨界に着く時刻(b = 2)、
       届いた進み具合(M = 1・300 Msun、初期スピンの位置 sigma は 1 つの節)
  6. f = 1e12 GeV: 初期スピンの座標 w0 と alpha の面に 4 つの区分を積んで、次の臨界に着く時刻と届いた進み具合
  7. 診断: 途中までしか解けなかった節の割合、χ が χ0 を越える節(2026-11-21 に見つけた解き手の誤り。作り直した表では 0 のはず)
  8. 初期スピンを決めたときに、表が使える時刻の上限(lookup8 が有効な値を返す最大の τ)。(alpha, log10 f) の面
2026-11-29: 2026-11-28 に束ね直した表(10 準位の帯、区分 -1 の作り直し、途中までの節は解けた範囲のまま)に合わせて、目次と注意を
書き直し、10 準位の帯の印と 8 ページ目を足した。前の表(2026-11-20 に束ねた)の図は、このスクリプトの前の版(コミット b37f71f)で描いたもの。
値はすべて表の節の値のまま(lookup8 が節のあいだで混ぜる前)。表で使えるのは τ ≤ min(tau_valid, TAU_MAX) / 10 の範囲だけなので、
その外は「届かない」と同じに斜線で見せる。
出力: out/reftab8_heatmaps.pdf
実行: cd research && PHYSREV_MPLSTYLE=<physrev.mplstyle の写し> ~/miniforge3/bin/python3 calc/plot_reftab8.py   (約 1 分、メモリ 3 GB)
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import reftab8 as R8  # noqa: E402
import sr  # noqa: E402

TAB = os.path.join(HERE, "out", "reftab8.npz")
OUT = os.path.join(HERE, "out", "reftab8_heatmaps.pdf")
# 体裁のファイル(plot_chisr_tables.py と同じ。PHYSREV_MPLSTYLE で場所を替えられる)
STYLE = os.environ.get("PHYSREV_MPLSTYLE") or os.path.expanduser("~/Dropbox/GraduateResearch/physrev_mplstyle-main/physrev.mplstyle")
plt.style.use(STYLE)
plt.rcParams["legend.frameon"] = False
plt.rcParams["font.family"] = ["DejaVu Sans", "Arial Unicode MS"]
plt.rcParams["axes.titlesize"] = 8.5
plt.rcParams["pdf.compression"] = 9
plt.rcParams["pdf.fonttype"] = 42

# plot_chisr_tables.py と同じ色: 一つの色相の連続(薄い = 小さい、濃い = 大きい)
SEQ = LinearSegmentedColormap.from_list("seq", ["#f1f4f9", "#a9bedb", "#5d81b4", "#2c4a78", "#14233d"])
INK = "#222222"
LINE = "#e09b24"                                          # 臨界の線(青の上で見える physrev の C1)


def seq_cmap():
    c = SEQ.copy()
    c.set_bad((0, 0, 0, 0))
    return c


def hatch_bg(ax):
    """NaN(届かない・表の外)の所は斜線で見せる。"""
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, facecolor="white", edgecolor="#b0b0b0",
                           hatch="////", lw=0, zorder=-10))


z = np.load(TAB)
prov = json.loads(str(z["provenance"]))
tab = R8.load_table(TAB)
AN, LF, MN, P8 = z["A_NODES"], z["LF_NODES"], z["M_NODES"], z["P8"]
DP = P8[1] - P8[0]
LT_RANGE = (-14.0, np.log10(R8.TAU_MAX / 10))
CONT = [-8, -6, -4, -2]
JS = 18                                                   # 初期スピンの位置 sigma の節(0.70)
NAME = {1: "211", 0: "322", -1: "433", -2: "544"}         # 区分を決める準位(その準位から育つ)
NEXT = {1: ["211", "322"], 0: ["322", "433"], -1: ["433", "544"], -2: ["544", "χ = 0"]}


def usable_lim(t):
    """節ごとに、表で使える log10 τ の上限(τ ≤ min(tau_valid, TAU_MAX)/10。解いていない節は NaN)。"""
    tv = np.minimum(t["tau_valid"].astype(float), R8.TAU_MAX)
    return np.where(t["status"] >= 0, np.log10(np.maximum(tv, 1e-300) / 10), np.nan)


def lt_level(t, b, js, il):
    """進み具合 b を初めて越える log10 τ、(alpha, log10 f) の面。使える範囲の外は NaN。"""
    k = int(round(b / DP))
    v = t["LT"][:, js, :, il, k].astype(float)
    lim = usable_lim(t)[:, js, :, il]
    return np.where(np.isfinite(v) & (v <= lim), v, np.nan)


def bmax_level(t, js, il):
    """使える範囲のうちに届いた進み具合(包絡の最大)、(alpha, log10 f) の面。"""
    L = t["LT"][:, js, :, il, :].astype(float)
    lim = usable_lim(t)[:, js, :, il]
    ok = np.isfinite(L) & (L <= lim[..., None])
    n = ok.sum(axis=-1)
    return np.where(np.isfinite(lim), P8[np.maximum(n - 1, 0)], np.nan)


def band10(p):
    """10 準位で解いた alpha の節の範囲(なければ None)。"""
    lv = z[f"levels_{'p' if p >= 0 else 'm'}{abs(p)}"]
    k = np.flatnonzero((lv == 10).any(axis=(1, 2, 3)))
    return (float(AN[k[0]]), float(AN[k[-1]])) if len(k) else None


def mark_band(ax, p):
    """10 準位の帯の両端を点線で示す。"""
    b = band10(p)
    if b:
        for a in b:
            ax.axvline(a, color=INK, lw=0.6, ls=(0, (1, 2)))


def lim_chi0(chi0):
    """初期スピン chi0 の BH に、表が使える log10 τ の上限。(alpha の節, log10 f の節) の面。lookup8 の規則のとおり、
    重みのある角の節(sigma の両隣と M の 2 節)の使える上限の最小。角に解いていない節があれば NaN(表は値を返せない)。
    544 の臨界より下(何も起きない)と、区分の sigma の節の外も NaN。戻り値は (面, alpha の節ごとの区分)。"""
    out = np.full((len(AN), len(LF)), np.nan)
    w0 = np.asarray(R8.w_of_chi(np.full(len(AN), float(chi0)), R8.crit(AN)), float)
    pp = np.asarray(R8.piece_of(w0)).astype(int)
    for i in range(len(AN)):
        p = int(pp[i])
        if p not in tab:
            continue
        t = tab[p]
        sn, sig = t["s_nodes"], w0[i] - p
        if not (sn[0] <= sig <= sn[-1]):
            continue
        j = int(np.clip(np.searchsorted(sn, sig) - 1, 0, len(sn) - 2))
        js = [j] if sig == sn[j] else [j + 1] if sig == sn[j + 1] else [j, j + 1]
        lim = usable_lim(t)[i][js]                                   # (sigma の角, F, M)
        out[i] = np.where(np.isfinite(lim).all(axis=(0, 2)), lim.min(axis=(0, 2)), np.nan)
    return out, pp


def tau_panel(ax, X, Y, V, title, xlog=True):
    hatch_bg(ax)
    pc = ax.pcolormesh(X, Y, V.T, cmap=seq_cmap(), vmin=LT_RANGE[0], vmax=LT_RANGE[1], shading="nearest", rasterized=True)
    if np.isfinite(V).sum() > 4:
        cs = ax.contour(X, Y, V.T, levels=CONT, colors="white", linewidths=0.5)
        ax.clabel(cs, fmt=lambda v: f"{v:.0f}", fontsize=6, inline_spacing=2)
    if xlog:
        ax.set_xscale("log")
    ax.set_title(title, loc="left")
    return pc


def bmax_panel(ax, X, Y, V, title, xlog=True):
    hatch_bg(ax)
    pc = ax.pcolormesh(X, Y, V.T, cmap=seq_cmap(), vmin=0, vmax=3, shading="nearest", rasterized=True)
    if xlog:
        ax.set_xscale("log")
    ax.set_title(title, loc="left")
    return pc


def axes_af(ax, row, col):
    if row == 1:
        ax.set_xlabel(r"$\alpha$")
    if col == 0:
        ax.set_ylabel(r"$\log_{10}(f/\mathrm{GeV})$")


def bad_region(ax):
    """直した解き手(BH の収支の確かめつき)で作り直した範囲(区分 -1、alpha ≥ 0.18、f ≤ 10^14.5 GeV)を枠で示す。
    2026-11-21 に見つけた解き手の誤りが入りえた範囲。"""
    ax.add_patch(Rectangle((0.18, LF[0]), AN[-1] - 0.18, 14.5 - LF[0], facecolor="none", edgecolor=LINE, lw=1.0, ls="--"))


with PdfPages(OUT) as pdf:
    # ---------- 1. 目次 ----------
    fig = plt.figure(figsize=(7.0, 8.4))
    fig.text(0.06, 0.95, "reftab8.npz(D18 の新しい値の表)のヒートマップ", fontsize=14, va="top")
    n10 = sum(int((z[f"levels_{k}"] == 10).sum()) for k in ("p1", "p0", "m1", "m2"))
    fig.text(0.06, 0.918, f"表: research/calc/out/reftab8.npz({int(z['n_nodes']):,} 節。Hoffman2 で解いた五つの組を 2026-11-28 に束ねた。"
             f"束ねたコードはコミット {prov['commit'][:7]})。図: research/calc/plot_reftab8.py", fontsize=7.5, va="top", color="#555555")
    lines = [
        ("", "表の中身",
         ["8 準位(211・322・411・422・433・511・533・544)の運動論を 1 個の量子から解いた節ごとの、スピンの進み具合の時刻。",
          f"区分 1・0 の α = {band10(1)[0]:.3f}–{band10(1)[1]:.3f} の {n10:,} 節は、311・522 を加えた 10 準位で解いた(図の点線の縦線のあいだ)。",
          "超放射の率は多倍長の連分数法、自己相互作用の率は相対論的な補正つき。共同研究者に渡している E21 の版(三準位)とは別物。",
          "スピンの座標 w: 臨界スピン(211・322・433・544、質量固定)で区切り、211 の臨界 = 1、322 = 0、433 = −1、544 = −2、χ = 0.995 = 2。",
          "区分 p: 初期スピンの w0 が (p, p+1] にある節(p = 1: 211 から育つ、0: 322、−1: 433、−2: 544)。σ = w0 − p は区分の中の位置。",
          "進み具合 b: 区分の中は b = (p + σ − w)/σ(0 で出発、1 で区分の下の臨界に着く)、その下は 1 から 1 ずつ(b = 2 で次の臨界)。",
          "時刻は log10(τ/eV yr)、τ = μT。スピンが最後に下を通る包絡で測る(戻りは別の配列 RZ)。M は 1 と 300 M☉ の 2 節。"]),
        ("2–5", "区分ごとの (α, log10 f) の面(σ = 0.70 の節)",
         ["(a)(d) b = 1: 区分の下の臨界に着く時刻。(b)(e) b = 2: その次の臨界に着く時刻。(c)(f) 届いた進み具合 b_max。",
          "斜線: 届かない、または表で使える範囲の外(τ ≤ min(解けた範囲, 1.3 eV yr)/10)。節のない α も斜線(区分 −1 は α < 0.08、−2 は α < 0.18)。",
          "白い等高線は log10 τ = −8, −6, −4, −2。"
          f"目安: μ = 0.71×10⁻¹² eV で T = 10⁷ 年は {np.log10(0.71e-12 * 1e7):.1f}、10¹⁰ 年は {np.log10(0.71e-12 * 1e10):.1f}。".replace("-", "−")]),
        ("6", "f = 10¹² GeV の面: 初期スピンの座標 w0 と α",
         ["4 つの区分を w0 の方向に積む(破線が臨界)。次の臨界に着く時刻(b = 1)と届いた進み具合。"]),
        ("7", "診断",
         ["途中までしか解けなかった節(status 1、計算の上限)の割合と、χ が χ0 を越える節の数(σ と M について数える)。"]),
        ("8", "初期スピンを決めたときに、表が使える時刻の上限",
         ["初期スピン χ0 = 0.5・0.7・0.9・0.99 の BH に、表が有効な値を返す最大の τ(lookup8 の規則: 角の節の使える上限の最小)。",
          "薄い所は、古い年齢で表が使えない所。上の軸は μ = 0.75×10⁻¹² eV のときの BH の質量。"]),
    ]
    y = 0.865
    for pg, head, body in lines:
        if pg:
            fig.text(0.06, y, f"p.{pg}", fontsize=9, va="top", color="#5d81b4")
        fig.text(0.14, y, head, fontsize=9, va="top")
        y -= 0.027
        for b in body:
            fig.text(0.14, y, b, fontsize=6.6, va="top", color="#333333", wrap=True)
            y -= 0.027
        y -= 0.012
    n_part = sum(int((tab[p]["status"] == 1).sum()) for p in R8.PIECES)
    fig.text(0.06, 0.155, "注意(2026-11-29)", fontsize=9, va="top", color=LINE)
    for i, s in enumerate([
            f"途中までしか解けなかった節({n_part:,} 節)は、解けた範囲のまま入れてある(2026-11-28 の決定。作り直さない)。表が使えるのは、",
            "解けた範囲の 1/10 までである。その外は、どのページでも斜線にした。初期スピンごとの使える上限は p.8 にある。",
            "区分 −1(433 から育つ)の α ≥ 0.18・f ≲ 10¹⁴·⁵ GeV(橙の破線の枠)は、直した解き手(BH の収支の確かめつき)で作り直した。",
            "前の表でこの範囲にあった、χ が χ0 を越える節(解き手の誤り)は、なくなった(p.7 の (e))。",
            "印の規則は、まだ作っていない。共同研究者に渡している E21 の版(三準位)とは別物である。"]):
        fig.text(0.06, 0.13 - 0.024 * i, s, fontsize=6.8, va="top", color="#333333")
    pdf.savefig(fig)
    plt.close(fig)

    # ---------- 2-5. 区分ごと ----------
    for p in R8.PIECES:
        t = tab[p]
        sig = float(t["s_nodes"][JS])
        fig, axs = plt.subplots(2, 3, figsize=(7.0, 5.7), layout="constrained", sharex=True, sharey=True)
        for r, il in enumerate((0, 1)):
            for c, b in enumerate((1.0, 2.0)):
                pc = tau_panel(axs[r, c], AN, LF, lt_level(t, b, JS, il),
                               f"({'abcdef'[3 * r + c]}) b = {b:g}: {NEXT[p][c]} の臨界に着く\n$M={MN[il]:g}\\,M_\\odot$"
                               if NEXT[p][c] != "χ = 0" else
                               f"({'abcdef'[3 * r + c]}) b = {b:g}: χ = 0 に着く\n$M={MN[il]:g}\\,M_\\odot$")
                axes_af(axs[r, c], r, c)
            pcm = bmax_panel(axs[r, 2], AN, LF, bmax_level(t, JS, il), f"({'abcdef'[3 * r + 2]}) 届いた進み具合\n$M={MN[il]:g}\\,M_\\odot$")
            axes_af(axs[r, 2], r, 2)
            if p == -1:
                for ax in axs[r]:
                    bad_region(ax)
            for ax in axs[r]:
                mark_band(ax, p)
        cb = fig.colorbar(pc, ax=axs[:, :2], location="bottom", shrink=0.7, pad=0.02, extend="min")
        cb.set_label("その進み具合を初めて越える時刻\n" r"$\log_{10}(\mu T/\mathrm{eV\,yr})$", fontsize=8)
        cb2 = fig.colorbar(pcm, ax=axs[:, 2], location="bottom", shrink=0.9, pad=0.02, extend="max")
        cb2.set_label("使える範囲のうちに届いた進み具合\n" r"$b_\mathrm{max}$", fontsize=8)
        fig.suptitle(f"区分 {p}: {NAME[p]} から育つ節(σ = {sig:.2f})", fontsize=10, x=0.01, ha="left")
        note = "b = 1 は区分の下の臨界、b = 2 はその次の臨界。"
        if p == -1:
            note += " 橙の破線の枠: 直した解き手で作り直した範囲。"
        if band10(p):
            note += " 点線の縦線のあいだ: 10 準位で解いた節。"
        if p in (-1, -2):
            note += f" α < {R8.A_MIN[p]} は節がない(雲が年齢のうちに育たず、値は χ0 のまま)。"
        fig.text(0.01, -0.02, note, fontsize=6.5, color="#555555")
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

    # ---------- 6. f = 1e12 GeV、(alpha, w0) の面 ----------
    kf = int(np.argmin(np.abs(LF - 12.0)))
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 6.0), layout="constrained", sharex=True, sharey=True)
    for r, il in enumerate((0, 1)):
        for p in R8.PIECES:
            t = tab[p]
            W0 = p + t["s_nodes"]
            V = np.stack([lt_level(t, 1.0, j, il)[:, kf] for j in range(len(W0))], 1)
            B = np.stack([bmax_level(t, j, il)[:, kf] for j in range(len(W0))], 1)
            # 区分のあいだ(w0 = p の行)は描かない: 節の座標そのままで描くと隣の区分と重なるので、区分ごとに描く
            pc = tau_panel(axs[r, 0], AN, W0, V, "")
            pcm = bmax_panel(axs[r, 1], AN, W0, B, "")
        axs[r, 0].set_title(f"({'ac'[r]}) b = 1: 次の臨界に着く時刻\n$M={MN[il]:g}\\,M_\\odot$", loc="left")
        axs[r, 1].set_title(f"({'bd'[r]}) 届いた進み具合\n$M={MN[il]:g}\\,M_\\odot$", loc="left")
        for ax in axs[r]:
            for w in (-1, 0, 1):
                ax.axhline(w, color=INK, lw=0.5, ls="--")
            ax.set_ylim(-2, 2)
        axs[r, 0].set_ylabel("初期スピンの座標 w0")      # 日本語と数式を同じ行に書くと日本語が出ない
        if r == 1:
            for ax in axs[r]:
                ax.set_xlabel(r"$\alpha$")
    box = dict(facecolor="white", edgecolor="none", pad=0.8)
    for w, s in ((1.5, "211 から育つ"), (0.5, "322 から"), (-0.5, "433 から"), (-1.5, "544 から")):
        axs[0, 0].text(0.0085, w, s, fontsize=6, va="center", bbox=box)
    cb = fig.colorbar(pc, ax=axs[:, 0], location="bottom", shrink=0.9, pad=0.02, extend="min")
    cb.set_label(r"$\log_{10}(\mu T/\mathrm{eV\,yr})$", fontsize=8)
    cb2 = fig.colorbar(pcm, ax=axs[:, 1], location="bottom", shrink=0.9, pad=0.02, extend="max")
    cb2.set_label(r"$b_\mathrm{max}$", fontsize=8)
    sup = str.maketrans("0123456789-.", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻·")
    fig.suptitle(f"f = 10{f'{LF[kf]:g}'.translate(sup)} GeV、初期スピンの座標 w0 と α の面(4 つの区分)", fontsize=10, x=0.01, ha="left")
    fig.text(0.01, -0.03, "w0 = 1: 211 の臨界、0: 322 の臨界、−1: 433 の臨界(破線)、−2: 544 の臨界、2: χ = 0.995。"
             "区分 −1・−2 の小さい α は節がない(斜線、値は χ0 のまま)。", fontsize=6.5, color="#555555")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

    # ---------- 7. 診断 ----------
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 5.6), layout="constrained", sharex=True, sharey=True)
    flat = list(axs.ravel())
    for i, p in enumerate(R8.PIECES):
        st = tab[p]["status"]
        solved = (st >= 0).sum(axis=(1, 3))
        frac = np.where(solved > 0, (st == 1).sum(axis=(1, 3)) / np.maximum(solved, 1), np.nan)
        ax = flat[i]
        hatch_bg(ax)
        pcf = ax.pcolormesh(AN, LF, frac.T, cmap=seq_cmap(), vmin=0, vmax=1, shading="nearest", rasterized=True)
        ax.set_xscale("log")
        ax.set_title(f"({'abcd'[i]}) 区分 {p}: 途中までの節の割合", loc="left")
    # χ が χ0 を越える節(区分 -1 だけで起きる): 包絡 env と戻り RZ から b = env - RZ < 0
    t = tab[-1]
    G = R8.G_LT
    LTm, RZm, st = t["LT"], t["RZ"], t["status"]
    up = np.zeros(st.shape)
    idx = np.argwhere(st >= 0)
    for c0 in range(0, len(idx), 1500):
        blk = idx[c0:c0 + 1500]
        L = LTm[blk[:, 0], blk[:, 1], blk[:, 2], blk[:, 3]]
        cnt = np.zeros((len(blk), len(G)), int)
        for k in range(L.shape[1]):
            cnt += L[:, k][:, None] <= G[None, :]
        env = P8[np.maximum(cnt - 1, 0)]
        bmin = (env - np.nan_to_num(RZm[blk[:, 0], blk[:, 1], blk[:, 2], blk[:, 3]].astype(float), nan=0.0)).min(axis=1)
        sig = t["s_nodes"][blk[:, 1]]
        cs = R8.crit(AN[blk[:, 0]])
        dchi = np.asarray(R8.chi_of_w(R8.w_of_b(np.minimum(bmin, 0.0), -1, sig), cs), float) - np.asarray(R8.chi_of_w(-1 + sig, cs), float)
        up[blk[:, 0], blk[:, 1], blk[:, 2], blk[:, 3]] = dchi
    n_up = (up > 0.01).sum(axis=(1, 3)).astype(float)
    n_up[(st >= 0).sum(axis=(1, 3)) == 0] = np.nan
    ax = flat[4]
    hatch_bg(ax)
    pcu = ax.pcolormesh(AN, LF, n_up.T, cmap=seq_cmap(), vmin=0, vmax=10, shading="nearest", rasterized=True)   # 0 の所は薄い色、節のない所は斜線
    ax.set_xscale("log")
    bad_region(ax)
    ax.set_title("(e) 区分 −1: χ が χ0 を 0.01 より\n越える節の数(σ 25 × M 2 のうち)", loc="left")
    flat[5].axis("off")
    flat[5].text(0.0, 0.95, "χ > χ0 は物理ではありえない\n(面積定理と角運動量の保存)。\n2026-11-21 に見つけた解き手の\n誤りの見える側。下がる向きの\n誤りは本物の段差として表に入る\nので、この図は誤りの下限。\n区分 1・0・−2 では 0。\n\n"
                 f"この表(2026-11-28 に束ねた)では、\n区分 −1 も {int(np.nansum(n_up))} 節。",
                 fontsize=7, va="top", color="#333333", transform=flat[5].transAxes)
    for r in range(2):
        for c in range(3):
            if not (r == 1 and c == 2):
                axes_af(axs[r, c], r, c)
    cb = fig.colorbar(pcf, ax=axs[0, :], location="bottom", shrink=0.6, pad=0.02)
    cb.set_label("途中までしか解けなかった節の割合(σ と M について)", fontsize=7.5)
    cb2 = fig.colorbar(pcu, ax=axs[1, :2], location="bottom", shrink=0.8, pad=0.02, extend="max")
    cb2.set_label("節の数", fontsize=7.5)
    fig.suptitle("診断: 途中までの節と、χ が χ0 を越える節", fontsize=10, x=0.01, ha="left")
    fig.text(0.01, -0.02, f"途中まで: 計算の上限({int(z['caps'].max()):.0e} 回)で止まった、または二つの設定の解が食い違った節。"
             "使える範囲は解けた範囲の 1/10 まで。".replace("e+0", "e"), fontsize=6.5, color="#555555")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

    # ---------- 8. 初期スピンを決めたときに、表が使える時刻の上限 ----------
    MU8 = 0.75e-12
    a_per_msun = float(sr.alpha_of(1.0, MU8))
    edges = [np.log10(MU8 * 10.0 ** e) for e in (7, 8, 9, 10)]                # 年齢 1e7・1e8・1e9・1e10 yr にあたる log10 τ
    cmap8 = ListedColormap(["#f1f4f9", "#a9bedb", "#5d81b4", "#2c4a78", "#14233d"])
    cmap8.set_bad((0, 0, 0, 0))
    norm8 = BoundaryNorm([-100.0] + edges + [10.0], cmap8.N)
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 6.9), layout="constrained", sharex=True, sharey=True)
    box = dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85)
    for ax, chi0, lab in zip(axs.ravel(), (0.5, 0.7, 0.9, 0.99), "abcd"):
        V, pp = lim_chi0(chi0)
        hatch_bg(ax)
        pc8 = ax.pcolormesh(AN, LF, V.T, cmap=cmap8, norm=norm8, shading="nearest", rasterized=True)
        ax.set_xscale("log")
        cut = np.flatnonzero(np.diff(pp) != 0)                                 # 区分が替わる所(alpha の節のあいだ)
        for k in cut:
            ax.axvline(np.sqrt(AN[k] * AN[k + 1]), color=INK, lw=0.5, ls="--")
        for i0, i1 in zip(np.r_[0, cut + 1], np.r_[cut, len(AN) - 1]):
            name = NAME.get(int(pp[i0]))
            if i1 - i0 >= 1:
                ax.text(np.sqrt(AN[i0] * AN[i1]), LF[0] + 0.35, name or "—", fontsize=5.5, ha="center", va="bottom", bbox=box)
        ax.set_title(f"({lab}) 初期スピン {chi0:g}", loc="left")
    for ax in axs[0]:
        sec = ax.secondary_xaxis("top", functions=(lambda a: a / a_per_msun, lambda m: m * a_per_msun))
        sec.set_xticks([2, 5, 10, 20, 40, 80], ["2", "5", "10", "20", "40", "80"])
        sec.minorticks_off()
        sec.set_xlabel("BH の質量 [太陽質量](上の軸。0.75×10⁻¹² eV のとき)", fontsize=7)
    for ax in axs[1]:
        ax.set_xlabel(r"$\alpha$")
    for ax in axs[:, 0]:
        ax.set_ylabel(r"$\log_{10}(f/\mathrm{GeV})$")
    cb = fig.colorbar(pc8, ax=axs, location="bottom", shrink=0.7, pad=0.02, ticks=edges, spacing="uniform")
    cb.ax.set_xticklabels(["10⁷", "10⁸", "10⁹", "10¹⁰"])
    cb.set_label("表が有効な値を返す年齢の上限 [年](0.75×10⁻¹² eV のとき。上限は μT で決まるので、ほかの μ では μ に反比例)", fontsize=7.5)
    fig.suptitle("初期スピンを決めたときに、表が使える年齢の上限", fontsize=10, x=0.01, ha="left")
    fig.text(0.01, -0.035, "いちばん濃い色: 10¹⁰ 年まで使える。薄い色: 古い年齢では使えない(途中までしか解けなかった節が角にある)。"
             "破線: 区分の境。下の数字: 育ち始める準位。\n"
             "値は lookup8 の規則のとおり、重みのある角の節(σ の両隣と M の 2 節)の使える上限の最小。"
             "この四つの初期スピンでは、どの α にも節がある(斜線の所はない)。", fontsize=6.3, color="#555555")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

print(f"wrote {os.path.relpath(OUT, os.path.join(HERE, '..', '..'))} ({os.path.getsize(OUT) / 1e6:.2f} MB)")
