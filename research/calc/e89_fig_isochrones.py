"""E89: 論文の図 1 の試し描き(2026-12-25)。スピンと質量の面に、年齢を変えた等時線を重ねる。値は単体版 share/chi_sr8 から引く。

  ~/miniforge3/bin/python3 e89_fig_isochrones.py [log10_f] [chi0]
印 0・1 の質量だけを線で描く(印 3・5 の質量は線を切る)。出力は out/e89_isochrones*.pdf・.png・.json(図に書いた数)。
log10_f を省くと 13.5(E91 で決めた値。出力の名前に _f13p5 が付く)。13.0 を渡すと E89 の図(名前に何も付かない)。
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SHARE = os.path.join(HERE, "..", "..", "share", "chi_sr8")
sys.path.insert(0, SHARE)
from chi_sr8 import ChiSR8  # noqa: E402

LF = float(sys.argv[1]) if len(sys.argv) > 1 else 13.5
CHI0 = float(sys.argv[2]) if len(sys.argv) > 2 else 0.7
MU = 0.71e-12                                      # [eV]
AGES = [1e7, 1e8, 1e9, 1e10]                       # [yr]
COL = ["#7fb5dc", "#3d8ac4", "#1b5fa5", "#08306b"]  # 1 つの色相で、年齢が大きいほど濃い
MASS = np.geomspace(5.0, 60.0, 500)                # [Msun]
LABELS = {13.0: {1e7: (20.5, 0.585), 1e8: (9.7, 0.56), 1e9: (6.5, 0.43), 1e10: (5.2, 0.255)},   # 曲線の名札の位置(f ごとに手で置いた)
          13.5: {1e7: (9.7, 0.56), 1e8: (6.5, 0.43), 1e9: (5.2, 0.255), 1e10: (5.2, 0.03)}}
LABEL = LABELS.get(LF, LABELS[13.0])
TAG = "" if LF == 13.0 else "_f" + ("%g" % LF).replace(".", "p")   # E89 の図(f = 10^13 GeV)の名前はそのまま。ほかの f は名前に付ける


def main():
    m = ChiSR8(os.path.join(SHARE, "chi_sr8_tables.npz"))
    alpha = m.alpha(MASS, MU)
    c211 = m.chic(alpha, 1)
    info = dict(log10_f=LF, chi0=CHI0, mu_eV=MU, mass_range=[float(MASS[0]), float(MASS[-1])], alpha_range=[float(alpha[0]), float(alpha[-1])], curves={})
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    ax.plot(MASS, c211, color="0.55", lw=1.0, ls=":")
    ax.axhline(CHI0, color="0.55", lw=0.8, ls=(0, (1, 3)))
    for T, col in zip(AGES, COL):
        chi, reg = m(MASS, CHI0, T, MU, 10.0 ** LF)
        ok = (reg == 0) | (reg == 1)
        ax.plot(MASS, np.where(ok, chi, np.nan), color=col, lw=1.7)
        on = ok & (chi < c211 + 0.02) & (chi < CHI0 - 0.02)          # 211 の臨界スピンまで落ちた質量
        down = ok & (chi < CHI0 - 0.05)                               # 0.05 より落ちた質量
        info["curves"]["%.0e" % T] = dict(share_flagged=float(1 - ok.mean()),
                                          flagged_mass=[float(MASS[~ok].min()), float(MASS[~ok].max())] if (~ok).any() else None,
                                          mass_spun_down=[float(MASS[down].min()), float(MASS[down].max())] if down.any() else None,
                                          mass_at_critical=[float(MASS[on].min()), float(MASS[on].max())] if on.any() else None,
                                          chi_min=float(chi[ok].min()), mass_of_chi_min=float(MASS[ok][np.argmin(chi[ok])]))
        ax.text(*LABEL[T], r"$10^{%d}$ yr" % np.log10(T), color="0.15", fontsize=7.5, ha="left", va="bottom")
    ax.text(58, CHI0 + 0.015, "born", fontsize=7.5, color="0.4", ha="right", va="bottom")
    ax.text(44, float(np.interp(44, MASS, c211)) + 0.03, "211 critical spin", fontsize=7.5, color="0.4", ha="right", va="bottom", rotation=0)
    ax.set_xscale("log")
    ax.set_xlim(MASS[0], MASS[-1])
    ax.set_xticks([5, 10, 20, 40, 60]); ax.set_xticklabels(["5", "10", "20", "40", "60"]); ax.minorticks_off()
    ax.set_ylim(0, 0.85)
    ax.set_xlabel(r"BH mass ($M_\odot$)")
    ax.set_ylabel(r"BH spin $\chi$")
    ax.set_title(r"$\mu=0.71\times10^{-12}$ eV, $f=10^{%g}$ GeV" % LF, fontsize=8.5)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, "out", "e89_isochrones" + TAG + "." + ext), dpi=220, bbox_inches="tight")
    json.dump(info, open(os.path.join(HERE, "out", "e89_isochrones" + TAG + ".json"), "w"), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
