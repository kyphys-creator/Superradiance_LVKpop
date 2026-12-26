"""E88: 論文の図 F2 の試し描き(2026-12-25)。BH 1 つのスピンの履歴を、f を変えて重ねる。値は単体版 share/chi_sr8 から引く。

  ~/miniforge3/bin/python3 e88_fig_histories.py [M_msun] [chi0]
印 0・1 の年齢だけを線で描く(印 3・5 の年齢は線を切る)。出力は out/e88_histories.pdf・.png と out/e88_histories.json(図に書いた数)。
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

M = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
CHI0 = float(sys.argv[2]) if len(sys.argv) > 2 else 0.7
MU = 0.71e-12                                      # [eV]
LF = [12.0, 13.0, 14.0]
LF_HI = 20.5
COL = ["#6baed6", "#2171b5", "#08306b"]         # 1 つの色相で、f が大きいほど濃い
T = np.geomspace(1e4, 1.4e10, 600)


def main():
    m = ChiSR8(os.path.join(SHARE, "chi_sr8_tables.npz"))
    alpha = float(m.alpha(M, MU))
    info = dict(M=M, chi0=CHI0, mu_eV=MU, alpha=alpha, chic_211=float(m.chic(alpha, 1)), chic_322=float(m.chic(alpha, 2)), curves={})
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    ax.axhline(info["chic_211"], color="0.6", lw=0.8, ls=":")
    for lf, col in list(zip(LF, COL)) + [(LF_HI, "k")]:
        chi, reg = m(M, CHI0, T, MU, 10.0 ** lf)
        ok = (reg == 0) | (reg == 1)
        y = np.where(ok, chi, np.nan)
        ax.plot(T, y, color=col, lw=1.6, ls="--" if lf == LF_HI else "-")
        half = 0.5 * (CHI0 + info["chic_211"])
        below = np.flatnonzero(ok & (chi < half))
        t_half = float(T[below[0]]) if len(below) else None
        dchi = np.abs(np.diff(chi))
        info["curves"]["%.1f" % lf] = dict(max_step_between_ages=float(dchi.max()), share_flagged=float(1 - ok.mean()), t_half_yr=t_half, chi_end=float(chi[-1]), regime_end=int(reg[-1]))
        if lf != LF_HI and t_half:
            ax.text(t_half * 1.25, half + 0.03, r"$10^{%d}$ GeV" % lf, color="0.15", fontsize=8, ha="left", va="bottom")
        elif lf != LF_HI:                           # 年齢のうちに半分まで落ちない曲線は、右の端に書く
            ax.text(T[-1] * 0.8, chi[-1] - 0.05, r"$f=10^{%d}$ GeV" % lf, color="0.15", fontsize=8, ha="right", va="top")
    ax.text(1.3e4, info["chic_211"] + 0.02, r"$10^{20.5}$ GeV", color="0.15", fontsize=8, ha="left", va="bottom")
    ax.text(1.2e10, info["chic_211"] - 0.02, "211 critical spin", fontsize=7, color="0.4", ha="right", va="top")
    ax.set_xscale("log")
    ax.set_xlim(T[0], T[-1])
    ax.set_ylim(0, 0.8 if CHI0 <= 0.7 else 1.0)
    ax.set_xlabel("BH age (yr)")
    ax.set_ylabel(r"BH spin $\chi$")
    ax.set_title(r"$M=%.0f\,M_\odot$, $\mu=0.71\times10^{-12}$ eV, $\chi_0=%.1f$" % (M, CHI0), fontsize=8.5)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, "out", "e88_histories." + ext), dpi=220, bbox_inches="tight")
    json.dump(info, open(os.path.join(HERE, "out", "e88_histories.json"), "w"), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
