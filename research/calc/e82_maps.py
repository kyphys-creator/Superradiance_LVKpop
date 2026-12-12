"""E82(続き): chi_SR の表(113 準位、公開コードで解いたもの)の全体を見るヒートマップ 4 枚(2026-12-11、ユーザー「それぞれの図を独立の画像として pdf にして」)。
表のファイルを読むだけで、新しい計算はしない。横は log10 f、縦は alpha、区分(最初に育つ準位 211・322・433・544)ごとに小さな図を並べる。
  map1_progress   : 表の終わりの年齢(mu T = TAU_MAX)までに届いたスピンの進み具合 b(臨界を 1 つ越えるごとに +1)。sigma 3 点、M = 1
  map2_time       : b = 1(最初の段階の終わり)に届く時刻 log10(mu T)。sigma 3 点、M = 1
  map3_provenance : (alpha, f) ごとに、sigma 25 点 x M 2 点の 50 節のうち、手を入れた解き手で解いた節の割合と、解けていない節の割合
  map4_mass       : b の M = 300 と M = 1 の差。sigma 3 点
引き渡す範囲 log10 f >= 11.25(DESIGN.md D24)だけを描く。解けていない節(status 1)は斜線、節のない所は白。
  map5_final_spin : 論文向けの試し描き。表を引いた終わりのスピン chi_f(alpha, f)(M = 30、年齢 1e8 年、初期スピン 0.9 と 0.69)。`python3 e82_maps.py final`
実行: research/calc から `python3 e82_maps.py [表のファイル]`(既定 out/work/reftab8_wm_20261211.npz)。出力 out/e82_maps/*.pdf と *.png。
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUTD = os.path.join(HERE, "out", "e82_maps")
TAGS = [("p1", r"from $|211\rangle$"), ("p0", r"from $|322\rangle$"), ("m1", r"from $|433\rangle$"), ("m2", r"from $|544\rangle$")]
PIECE = {"p1": 1, "p0": 0, "m1": -1, "m2": -2}
SIG = [(24, "top of the piece"), (12, "middle"), (0, "bottom")]
LF_MIN = 11.25
PUR = LinearSegmentedColormap.from_list("pur", plt.get_cmap("Purples")(np.linspace(0.25, 1, 256))[::-1])
DIV = LinearSegmentedColormap.from_list("bo", ["#b35806", "#f1a340", "#d9d9d9", "#67a9cf", "#2166ac"])
plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42})


def edges(x, log=False):
    x = np.log(x) if log else np.asarray(x, float)
    e = np.concatenate([[x[0] - (x[1] - x[0]) / 2], (x[1:] + x[:-1]) / 2, [x[-1] + (x[-1] - x[-2]) / 2]])
    return np.exp(e) if log else e


def load(path):
    z = np.load(path, allow_pickle=True)
    T = dict(A=z["A_NODES"], LF=z["LF_NODES"], P8=z["P8"], path=path)
    keep = T["LF"] >= LF_MIN - 1e-9
    T["LF"] = T["LF"][keep]
    T["keep"] = keep
    for t, _ in TAGS:
        LT = z["LT_" + t][:, :, keep]
        fin = np.isfinite(LT)
        idx = np.where(fin.any(-1), LT.shape[-1] - 1 - np.argmax(fin[..., ::-1], axis=-1), 0)
        T[t] = dict(b=T["P8"][idx], t1=LT[..., int(np.argmin(np.abs(T["P8"] - 1.0)))], st=z["status_" + t][:, :, keep], S=z["S_NODES_" + t])
    return T


def panel(ax, T, val, st, **kw):
    """val, st: [alpha, f]。status 0 の節だけ色、status 1 は斜線、節なしは白。"""
    X, Y = edges(T["LF"]), edges(T["A"], log=True)
    m = ax.pcolormesh(X, Y, np.ma.masked_where((st != 0) | ~np.isfinite(val), val), rasterized=True, **kw)
    un = np.ma.masked_where(st != 1, np.ones_like(val))
    if un.count():
        ax.pcolor(X, Y, un, hatch="//////", alpha=0.0, lw=0)
        ax.pcolormesh(X, Y, un, cmap="Greys", vmin=0, vmax=3, rasterized=True, zorder=0)
    ax.set_yscale("log")
    ax.set_yticks([0.01, 0.03, 0.1, 0.3])
    ax.set_yticklabels(["0.01", "0.03", "0.1", "0.3"])
    ax.set_xticks([12, 14, 16, 18, 20])
    ax.tick_params(length=2, width=0.5)
    return m


def grid(T, nrow, title, rowlab):
    fig, axs = plt.subplots(nrow, 4, figsize=(7.4, 1.75 * nrow + 0.9), sharex=True, sharey=True, squeeze=False)
    for j, (t, lab) in enumerate(TAGS):
        axs[0, j].set_title(lab, fontsize=8)
        axs[-1, j].set_xlabel(r"$\log_{10}(f_a/\mathrm{GeV})$")
    for i in range(nrow):
        axs[i, 0].set_ylabel(rowlab[i] + "\n" + r"$\alpha$")
    fig.suptitle(title, fontsize=9, y=0.995)
    fig.subplots_adjust(left=0.1, right=0.875, top=1 - 0.55 / (1.75 * nrow + 0.9), bottom=0.5 / (1.75 * nrow + 0.9), wspace=0.06, hspace=0.08)
    return fig, axs


def cbar(fig, axs, m, label, **kw):
    p0, p1 = axs[-1, -1].get_position(), axs[0, -1].get_position()
    cax = fig.add_axes([0.89, p0.y0, 0.013, p1.y1 - p0.y0])
    c = fig.colorbar(m, cax=cax, **kw)
    c.set_label(label)
    c.ax.tick_params(length=2, width=0.5)
    return c


def save(fig, name):
    os.makedirs(OUTD, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUTD, name + "." + ext), dpi=250)
    plt.close(fig)
    print("->", os.path.join(OUTD, name + ".pdf"))


def siglab(T):
    return [r"$\sigma$: %s" % lab for _, lab in SIG]


def map1(T):
    fig, axs = grid(T, 3, r"Spin-down progress $b$ reached by the end of the table ($M=1\,M_\odot$)", siglab(T))
    for i, (s, _) in enumerate(SIG):
        for j, (t, _) in enumerate(TAGS):
            m = panel(axs[i, j], T, T[t]["b"][:, s, :, 0], T[t]["st"][:, s, :, 0], cmap="Blues", vmin=0, vmax=5)
    cbar(fig, axs, m, r"$b$ (0: no spin-down; $+1$ per critical spin crossed)", ticks=[0, 1, 2, 3, 4, 5])
    save(fig, "map1_progress")


def map2(T):
    v = np.concatenate([T[t]["t1"][:, [s for s, _ in SIG], :, 0].ravel() for t, _ in TAGS])
    lo, hi = np.floor(np.nanmin(v)), np.ceil(np.nanmax(v))
    fig, axs = grid(T, 3, r"Time at which the first stage ends ($b=1$), $M=1\,M_\odot$; white inside the range: not reached", siglab(T))
    for i, (s, _) in enumerate(SIG):
        for j, (t, _) in enumerate(TAGS):
            m = panel(axs[i, j], T, T[t]["t1"][:, s, :, 0], T[t]["st"][:, s, :, 0], cmap=PUR, vmin=lo, vmax=hi)
    cbar(fig, axs, m, r"$\log_{10}(\mu T\,/\,\mathrm{eV\,yr})$ at $b=1$")
    save(fig, "map2_time")


def map3(T):
    mod = {t: np.zeros(T[t]["st"].shape, bool) for t, _ in TAGS}
    full = np.arange(len(T["keep"]))
    fmap = -np.ones(len(T["keep"]), int)
    fmap[T["keep"]] = np.arange(T["keep"].sum())
    n_mod = 0
    for d in ("wmprod5_full", "wmprod6_full", "wmprod7_full"):
        p = os.path.join(HERE, "out", "work", d, "solved_keys.npy")
        if not os.path.exists(p):
            continue
        for k in np.load(p):
            t = [x for x, v in PIECE.items() if v == k[0]][0]
            if fmap[k[3]] >= 0:
                mod[t][k[1], k[2], fmap[k[3]], k[4]] = True
                n_mod += 1
    del full
    fig, axs = grid(T, 2, "Where the nodes come from: share of the 50 nodes (25 initial spins, 2 masses) at each point", ["modified solver", "not solved"])
    tot = dict(mod=0, un=0, n=0)
    for j, (t, _) in enumerate(TAGS):
        st = T[t]["st"]
        have = (st >= 0).sum(axis=(1, 3))
        with np.errstate(invalid="ignore", divide="ignore"):
            fm = np.where(have > 0, (mod[t] & (st == 0)).sum(axis=(1, 3)) / have, np.nan)
            fu = np.where(have > 0, (st == 1).sum(axis=(1, 3)) / have, np.nan)
        ok = np.where(have > 0, 0, -1)
        m0 = panel(axs[0, j], T, fm, ok, cmap="Blues", vmin=0, vmax=1)
        m1 = panel(axs[1, j], T, fu, ok, cmap="Oranges", vmin=0, vmax=1)
        tot["mod"] += int((mod[t] & (st == 0)).sum()); tot["un"] += int((st == 1).sum()); tot["n"] += int((st >= 0).sum())
    for i, (m, lab) in enumerate(((m0, "share solved with the modified solver"), (m1, "share not solved"))):
        p = axs[i, -1].get_position()
        c = fig.colorbar(m, cax=fig.add_axes([0.89, p.y0, 0.013, p.y1 - p.y0]))
        c.set_label(lab, fontsize=7)
        c.ax.tick_params(length=2, width=0.5)
    save(fig, "map3_provenance")
    print("map3: nodes in the drawn range", tot["n"], " modified solver", tot["mod"], " not solved", tot["un"], " (keys read", n_mod, ")")


def map4(T):
    d = {t: T[t]["b"][..., 1] - T[t]["b"][..., 0] for t, _ in TAGS}
    both = {t: np.where((T[t]["st"][..., 0] == 0) & (T[t]["st"][..., 1] == 0), 0, np.where((T[t]["st"][..., 0] < 0), -1, 1)) for t, _ in TAGS}
    vm = max(float(np.nanmax(np.abs(d[t][:, [s for s, _ in SIG]][both[t][:, [s for s, _ in SIG]] == 0]))) for t, _ in TAGS if (both[t] == 0).any())
    fig, axs = grid(T, 3, r"Effect of the black-hole mass: $b(M=300\,M_\odot)-b(M=1\,M_\odot)$ at the end of the table", siglab(T))
    for i, (s, _) in enumerate(SIG):
        for j, (t, _) in enumerate(TAGS):
            m = panel(axs[i, j], T, d[t][:, s], both[t][:, s], cmap=DIV, vmin=-vm, vmax=vm)
    cbar(fig, axs, m, r"$\Delta b$")
    save(fig, "map4_mass")
    print("map4: max |Delta b| in the drawn slices %.3g" % vm)


if __name__ == "__main__" and "final" not in sys.argv:
    T = load(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "out", "work", "reftab8_wm_20261211.npz"))
    map1(T); map2(T); map3(T); map4(T)


def map5(path, M=30.0, T=1e8, chis=(0.9, 0.69), na=220, nf=186):
    """論文向けの試し描き: 表を引いた終わりのスピン chi_f(alpha, f)。質量 M [Msun]、年齢 T [yr]、初期スピン chis。右の軸は mu [eV]。
    値と印は chisr8.chi_sr8(引き渡す版と同じ規則)。印 3(値を返さない)は斜線、印 5(節のあいだで補間できない)は点の網。"""
    import chisr8 as C8
    import sr
    tab = C8.unpack(C8.pack(path))
    al = np.geomspace(0.0081, 0.499, na)
    lf = np.linspace(LF_MIN, 20.5, nf)
    A, F = np.meshgrid(al, lf, indexing="ij")
    mu = A / sr.alpha_of(M, 1.0)
    fig, axs = plt.subplots(1, len(chis), figsize=(3.6 * len(chis) + 0.6, 3.3), sharey=True, squeeze=False)
    X, Y = edges(lf), edges(al, log=True)
    for j, c0 in enumerate(chis):
        chi, reg = C8.chi_sr8(tab, np.full(A.size, M), np.full(A.size, c0), np.full(A.size, T), mu.ravel(), 10.0 ** F.ravel())
        chi, reg = chi.reshape(A.shape), reg.reshape(A.shape)
        valid = reg != 3                         # 印 3: 値を返さない(斜線)。印 5: 節のあいだで補間できない(値は塗り、点の網を重ねる)
        ax = axs[0, j]
        m = ax.pcolormesh(X, Y, np.ma.masked_where(~valid, chi), cmap="Blues_r", vmin=0, vmax=1, rasterized=True)
        bad = np.ma.masked_where(valid, np.ones_like(chi))
        if bad.count():
            ax.pcolormesh(X, Y, bad, cmap="Greys", vmin=0, vmax=3, rasterized=True, zorder=0)
            ax.pcolor(X, Y, bad, hatch="//////", alpha=0.0, lw=0)
        plt.rcParams["hatch.linewidth"] = 0.4
        ax.contourf(lf, al, (reg == 5).astype(float), levels=[0.5, 1.5], colors="none", hatches=["...."])
        ax.contour(lf, al, (reg == 5).astype(float), levels=[0.5], colors="0.25", linewidths=0.35)
        nreg = {int(r): int((reg == r).sum()) for r in np.unique(reg)}
        ax.contour(lf, al, np.where(valid, c0 - chi, np.nan), levels=[0.01], colors="k", linewidths=0.6)
        ax.set_yscale("log")
        ax.set_yticks([0.01, 0.03, 0.1, 0.3])
        ax.set_yticklabels(["0.01", "0.03", "0.1", "0.3"])
        ax.set_xlabel(r"$\log_{10}(f_a/\mathrm{GeV})$")
        ax.set_title(r"$\chi_i = %.2f$" % c0, fontsize=8)
        ax.tick_params(length=2, width=0.5)
        print("map5: chi_i %.2f  regimes %s  chi_f min %.3f  points with spin-down > 0.01: %.1f%%" % (c0, nreg, np.nanmin(np.where(valid, chi, np.nan)), 100 * ((c0 - chi > 0.01) & valid).mean()))
    axs[0, 0].set_ylabel(r"$\alpha = G M \mu$")
    sec = axs[0, -1].secondary_yaxis("right", functions=(lambda a: a / sr.alpha_of(M, 1.0), lambda u: u * sr.alpha_of(M, 1.0)))
    sec.set_ylabel(r"$\mu$ [eV]")
    sec.tick_params(length=2, width=0.5)
    fig.suptitle(r"Final spin from the table: $M = %g\,M_\odot$, age $10^{%d}$ yr" % (M, round(np.log10(T))) + "\nline: spin-down of 0.01;  dots: flagged, no interpolation between nodes;  hatched: no value", fontsize=8)
    fig.subplots_adjust(left=0.09, right=0.8, top=0.8, bottom=0.14, wspace=0.06)
    p = axs[0, -1].get_position()
    c = fig.colorbar(m, cax=fig.add_axes([0.9, p.y0, 0.015, p.y1 - p.y0]))
    c.set_label(r"final spin $\chi_f$")
    save(fig, "map5_final_spin")


if __name__ == "__main__" and "final" in sys.argv:
    map5([a for a in sys.argv[1:] if a.endswith(".npz")][0] if any(a.endswith(".npz") for a in sys.argv[1:]) else os.path.join(HERE, "out", "work", "reftab8_wm_20261211.npz"))
