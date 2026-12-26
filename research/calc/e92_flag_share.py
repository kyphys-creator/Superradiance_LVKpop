"""E92: 単体版 share/chi_sr8 が値を返さない(印 3・5)割合を、(mu, f) の面で、年齢の分布について平均して数える(2026-12-25)。

  ~/miniforge3/bin/python3 e92_flag_share.py
BH 1 つ(質量 M、生まれたスピン chi0、合体の赤方偏移 z = 0.3)について、年齢を share/ages の模型の分位点 K = 16 個に置き、
印 3・5 が付く年齢の割合を出す。観測のカタログは使わない(手元にない)。質量の分布の重みもかけない。
  場合: 2 世代目(chi0 = 0.69、年齢は 2 世代目の模型)、1 世代目(chi0 = 0.3 と 0.9、年齢は 1 世代目の模型)。
  面  : mu = 1e-13〜1e-11 eV(対数で 61 点)、log10 f = 11.25〜20.5(75 点)。
出力: out/e92_flag_share.json(数)、out/e92_flag_share.npz(面の配列)、out/e92_flag_share.pdf・.png(2 世代目の図)。
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
for d in ("chi_sr8", "ages"):
    sys.path.insert(0, os.path.join(HERE, "..", "..", "share", d))
from chi_sr8 import ChiSR8  # noqa: E402
from ages import AgeModel  # noqa: E402

Z = 0.3
K = 16
MASSES = [10.0, 20.0, 30.0, 40.0, 60.0]
CASES = [("2G_chi0.69", 2, 0.69), ("1G_chi0.30", 1, 0.30), ("1G_chi0.90", 1, 0.90)]
MU = np.geomspace(1e-13, 1e-11, 61)
LF = np.linspace(11.25, 20.5, 75)
MU_REF = 0.71e-12


def main():
    m = ChiSR8(os.path.join(HERE, "..", "..", "share", "chi_sr8", "chi_sr8_tables.npz"))
    am = AgeModel()
    MUg, LFg = np.meshgrid(MU, LF, indexing="ij")
    out = dict(z=Z, K=K, masses=MASSES, mu_range=[float(MU[0]), float(MU[-1])], lf_range=[float(LF[0]), float(LF[-1])], cases={})
    arrays = {}
    for name, gen, chi0 in CASES:
        T = np.asarray(am.nodes(gen, np.array([Z]), K=K))[0]                  # [yr]、K 個
        out["cases"][name] = dict(ages_yr=[float(T[0]), float(np.median(T)), float(T[-1])], by_mass={})
        for M in MASSES:
            a = m.alpha(M, MU)
            inr = (a >= 0.008) & (a <= 0.5)                                    # alpha が表の範囲にある mu
            s3 = np.zeros(MUg.shape)
            s5 = np.zeros(MUg.shape)
            for Tk in T:
                _, reg = m(M, chi0, Tk, MUg, 10.0 ** LFg)
                s3 += (reg == 3) / K
                s5 += (reg == 5) / K
            sh = s3 + s5
            arrays["%s_M%g" % (name, M)] = sh
            arrays["%s_M%g_s3" % (name, M)] = s3
            ins = sh[inr]                                                      # 表の alpha の範囲の中だけ
            jref = int(np.argmin(np.abs(np.log(MU / MU_REF))))
            out["cases"][name]["by_mass"]["%g" % M] = dict(
                mu_in_table=[float(MU[inr].min()), float(MU[inr].max())] if inr.any() else None,
                mean_share=float(ins.mean()), mean_share_3=float(s3[inr].mean()), mean_share_5=float(s5[inr].mean()),
                area_share_gt_0p1=float(np.mean(ins > 0.1)), area_share_gt_0p5=float(np.mean(ins > 0.5)),
                alpha_at_mu_ref=float(a[jref]), mean_share_at_mu_ref=float(sh[jref].mean()), max_share_at_mu_ref=float(sh[jref].max()),
                mean_share_alpha_gt_0p5=float(sh[a > 0.5].mean()) if (a > 0.5).any() else None)
    # alpha で見た割合: f について平均した割合を、alpha の帯ごとに(質量 5 通りをまとめる)
    bands = [(0.008, 0.05), (0.05, 0.10), (0.10, 0.15), (0.15, 0.21), (0.21, 0.30), (0.30, 0.40), (0.40, 0.50)]
    for name, _, _ in CASES:
        prof = {}
        for lo, hi in bands:
            vals = []
            for M in MASSES:
                a = m.alpha(M, MU)
                sel = (a >= lo) & (a < hi)
                if sel.any():
                    vals.append(arrays["%s_M%g" % (name, M)][sel])
            v = np.concatenate(vals) if vals else np.zeros((0, len(LF)))
            lowf = LF <= 13.25
            prof["%.3g-%.3g" % (lo, hi)] = dict(n_mu=int(v.shape[0]), mean=float(v.mean()), mean_lf_le_13p25=float(v[:, lowf].mean()),
                                               mean_lf_13p25_18=float(v[:, (~lowf) & (LF <= 18)].mean()), mean_lf_gt_18=float(v[:, LF > 18].mean()))
        out["cases"][name]["by_alpha"] = prof
        print(name, "by alpha", {k: (round(d["mean"], 3), round(d["mean_lf_le_13p25"], 3), round(d["mean_lf_13p25_18"], 3), round(d["mean_lf_gt_18"], 3)) for k, d in prof.items()})
    np.savez_compressed(os.path.join(HERE, "out", "e92_flag_share.npz"), MU=MU, LF=LF, **arrays)
    json.dump(out, open(os.path.join(HERE, "out", "e92_flag_share.json"), "w"), indent=1)
    for name in out["cases"]:
        print(name, "ages", ["%.2e" % x for x in out["cases"][name]["ages_yr"]])
        for M, d in out["cases"][name]["by_mass"].items():
            print("  M", M, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items() if k != "mu_in_table"})
    # 図: 2 世代目。1 つの色相の濃淡(値を返さない年齢の割合)。alpha が表の外の mu は灰色
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    fig, axs = plt.subplots(1, len(MASSES), figsize=(7.0, 2.3), sharey=True, constrained_layout=True)
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("0.82")
    for ax, M in zip(axs, MASSES):
        a = m.alpha(M, MU)
        sh = np.where(((a >= 0.008) & (a <= 0.5))[:, None], arrays["2G_chi0.69_M%g" % M], np.nan)
        im = ax.pcolormesh(np.log10(MU), LF, np.ma.masked_invalid(sh).T, cmap=cmap, vmin=0, vmax=1, shading="nearest", rasterized=True)
        ax.axvline(np.log10(MU_REF), color="k", lw=0.6, ls=":")
        ax.set_title(r"$%g\,M_\odot$" % M, fontsize=9)
        ax.set_xlabel(r"$\log_{10}\mu$ (eV)")
    axs[0].set_ylabel(r"$\log_{10} f$ (GeV)")
    fig.colorbar(im, ax=axs, shrink=0.9, label="share of ages with no value")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, "out", "e92_flag_share." + ext), dpi=200)


if __name__ == "__main__":
    main()
