"""E32 の作り直しの前後を、(alpha, log10 f) の面で見る図(見るための図。ノートの図ではない)。

パネル:
  (a) 作り直す前の表: 途中までしか解けていない節(status 1)の割合(初期スピンの位置・M・区分について数える)
  (b) 束ね直した表: 同じ割合
  (c) 値が変わる範囲(alpha >= 0.2、f >= 1e15 GeV)の、前から全年齢まで解けていた節: 新しい曲線が前の曲線から 0.03 より大きく
      動いた節の割合(時刻のずれ 2% を許した |dchi| の最大、mu T <= 0.13 eV yr)
  (d) 同じ節の、動きの最大
入力: out/work/reftab8_d18_20261128.npz、out/work/reftab8_e32_20261130.npz、out/e32_rebuild.json(e32_rebuild.py count・change)
出力: out/e32_rebuild_maps.pdf
実行: cd research && ~/miniforge3/bin/python3 calc/plot_e32_rebuild.py
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e32_rebuild as E  # noqa: E402
import reftab8 as R  # noqa: E402

STYLE = os.environ.get("PHYSREV_MPLSTYLE") or os.path.expanduser("~/Dropbox/GraduateResearch/physrev_mplstyle-main/physrev.mplstyle")
plt.style.use(STYLE)
plt.rcParams["font.family"] = ["DejaVu Sans", "Arial Unicode MS"]
plt.rcParams["axes.titlesize"] = 8.5
plt.rcParams["pdf.compression"] = 9
plt.rcParams["pdf.fonttype"] = 42
# plot_reftab8.py と同じ色: 一つの色相の連続(薄い = 小さい、濃い = 大きい)
SEQ = LinearSegmentedColormap.from_list("seq", ["#f1f4f9", "#a9bedb", "#5d81b4", "#2c4a78", "#14233d"])
SEQ.set_bad((0, 0, 0, 0))
LINE = "#e09b24"


def hatch_bg(ax):
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, facecolor="white", edgecolor="#b0b0b0", hatch="////", lw=0, zorder=-10))


def partial_share(path):
    z = np.load(path)
    n = np.zeros((len(R.A_NODES), len(R.LF_NODES)))
    k = np.zeros_like(n)
    for p in R.PIECES:
        st = z[f"status_{R.PIECE_TAG[p]}"]
        n += (st >= 0).sum(axis=(1, 3))
        k += (st == 1).sum(axis=(1, 3))
    return np.where(n > 0, k / np.maximum(n, 1), np.nan), int(k.sum())


def region_box(ax):
    ax.add_patch(Rectangle((R.REGION_A_MIN, R.REGION_LF_MIN), R.A_NODES[-1] * 1.03 - R.REGION_A_MIN, R.LF_NODES[-1] + 0.125 - R.REGION_LF_MIN, facecolor="none",
                           edgecolor=LINE, lw=1.0, ls="--"))


def main():
    d = json.load(open(os.path.join(E.OUT, "e32_rebuild.json")))
    mp = d["change"]["region_full_nodes"]["map"]
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 6.0), constrained_layout=True)
    for ax, path, lab in ((axs[0, 0], E.OLD, "(a) 作り直す前: 途中までの節の割合"), (axs[0, 1], E.NEW, "(b) 束ね直した表: 途中までの節の割合")):
        s, k = partial_share(path)
        hatch_bg(ax)
        pc = ax.pcolormesh(R.A_NODES, R.LF_NODES, s.T, cmap=SEQ, vmin=0, vmax=1, shading="nearest", rasterized=True)
        ax.set_xscale("log")
        ax.set_xlim(0.05, R.A_NODES[-1] * 1.03)
        ax.set_xticks([0.05, 0.1, 0.2, 0.5])
        ax.set_xticklabels(["0.05", "0.1", "0.2", "0.5"])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        region_box(ax)
        ax.set_title(f"{lab}({k:,} 節)", loc="left")
        ax.set_ylabel(r"$\log_{10}(f/\mathrm{GeV})$")
        ax.set_xlabel(r"$\alpha$")
        fig.colorbar(pc, ax=ax, pad=0.01)
    a, lf = np.array(mp["alpha"]), np.array(mp["log10_f"])
    for ax, v, lab, vmax in ((axs[1, 0], np.array(mp["share_above_0p03"], float), "(c) 範囲の内: 0.03 より大きく動いた節の割合", 1.0),
                             (axs[1, 1], np.array(mp["max"], float), "(d) 範囲の内: 動きの最大 |Δχ|", 0.3)):
        hatch_bg(ax)
        pc = ax.pcolormesh(a, lf, v.T, cmap=SEQ, vmin=0, vmax=vmax, shading="nearest", rasterized=True)
        ax.set_xscale("log")
        ax.set_xticks([0.2, 0.3, 0.4, 0.5])
        ax.set_xticklabels(["0.2", "0.3", "0.4", "0.5"])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(lab, loc="left")
        ax.set_ylabel(r"$\log_{10}(f/\mathrm{GeV})$")
        ax.set_xlabel(r"$\alpha$")
        fig.colorbar(pc, ax=ax, pad=0.01, extend="max" if vmax < 1 else "neither")
    fig.suptitle("E32 の作り直しの前後(破線の枠は、値が変わる範囲 α ≥ 0.2、f ≥ 10¹⁵ GeV。(c)・(d) は、前から全年齢まで解けていた節)", fontsize=8.5, x=0.01, ha="left")
    out = os.path.join(E.OUT, "e32_rebuild_maps.pdf")
    fig.savefig(out)
    print(out)


if __name__ == "__main__":
    main()
