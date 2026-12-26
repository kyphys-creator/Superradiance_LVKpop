"""E41 の仕組みの図(2026-12-22): 1 点について、平らな時空の式の解と Teukolsky の表の解の、スピンと雲の占有の時間変化を重ねる。

  python3 e41_mechanism_fig.py [pid]
入力は Refs/code/wm_runs_pts/pid<番号>/{N8, N8kerr_all}(git に入れない。E35・E45 の実行の結果)。
出力は out/e41_mechanism.pdf・.png と out/e41_mechanism.json(図に書いた数)。公開コードのコードも表の値も写さない。
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out")
import e35_wm_points as E35  # noqa: E402
import e39_level_growth as G  # noqa: E402

PID = int(sys.argv[1]) if len(sys.argv) > 1 else 3107
KINDS = [("N8", "flat-space GW rates", "#0072B2"), ("N8kerr_all", "Kerr (Teukolsky) GW rates", "#D55E00")]
LEVELS = [("322", "322 cloud", "-"), ("m3", "l = m = 3 levels (433, 533, ...), summed", "--")]
T0, T1 = 1e4, 1.4e10


def thin(t, n=500):
    """対数の時刻で等間隔に近い n 点の番号(図のファイルを小さくする)。"""
    g = np.geomspace(max(t[0], T0), min(t[-1], T1), n)
    return np.unique(np.clip(np.searchsorted(t, g), 0, len(t) - 1))


def main():
    pt = next(p for p in E35.points() if p["pid"] == PID)
    runs = {}
    for kind, _, _ in KINDS:
        rr = G.read_run(E35.run_dir(pt, kind))
        ok = rr["t"] > 0
        runs[kind] = dict(t=rr["t"][ok], chi=rr["chi"][ok], u={"322": rr["u"][rr["modes"].index((3, 2, 2))][ok], "m3": sum(rr["u"][i] for i, k in enumerate(rr["modes"]) if k[1] == k[2] == 3)[ok]},
                          m3each=[(G.label(k), rr["t"][ok], rr["u"][i][ok]) for i, k in enumerate(rr["modes"]) if k[1] == k[2] == 3],
                          umax_out={G.label(k): float(rr["u"][i].max()) for i, k in enumerate(rr["modes"]) if k in ((7, 2, 2), (8, 2, 2))},
                          top=sorted(((float(rr["u"][i].max()), G.label(k)) for i, k in enumerate(rr["modes"])), reverse=True)[:6])
    lo = max(r["chi"][-1] for r in runs.values())                      # 二度目の降下のあとのスピン
    hi = min(float(np.interp(1e5, r["t"], r["chi"])) for r in runs.values())   # 322 が下げきったあとの段のスピン
    mid = 0.5 * (lo + hi)
    info = dict(pid=PID, M=pt["M"], chi0=pt["chi0"], alpha=pt["alpha"], log10_f=float(np.log10(pt["f"])), plateau=hi, final=lo, mid=mid, top={k: r["top"] for k, r in runs.items()})

    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.4, 5.6), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.15], hspace=0.08))
    for kind, lab, col in KINDS:
        r = runs[kind]
        i = thin(r["t"])
        a1.plot(r["t"][i], r["chi"][i], color=col, lw=2, label=lab)
        below = np.flatnonzero(r["chi"] < mid)
        info["t_drop_" + kind] = float(r["t"][below[0]]) if len(below) else None
        if len(below):
            a1.plot(r["t"][below[0]], mid, "o", color=col, ms=6, mec="w", mew=1, zorder=5)
        for k, name, ls in LEVELS:
            a2.plot(r["t"][i], r["u"][k][i], color=col, lw=2, ls=ls)
        # 降下の直前(0.9 倍の年齢)の 322 の占有と、322 の減り方 1/N = 1/N0 + R t の傾き R(消滅の率にあたる)
        td = info["t_drop_" + kind]
        info["u322_before_drop_" + kind] = float(np.interp(0.9 * td, r["t"], r["u"]["322"]))
        w = (r["t"] > 1e6) & (r["t"] < 0.5 * td)
        info["ann_slope_" + kind] = float(np.polyfit(r["t"][w], 1 / r["u"]["322"][w], 1)[0])
        info["umax_722_822_" + kind] = r["umax_out"]
        info["m3_first_" + kind] = max(((float(np.interp(td, rr_t, rr_u)), lab) for lab, rr_t, rr_u in r["m3each"]))[1]
    info["ann_slope_ratio"] = info["ann_slope_N8kerr_all"] / info["ann_slope_N8"]
    # 当てはめの範囲を変えた傾きの比(範囲の下端 yr、上端 = 落ちる年齢の何倍か)
    def slope(kind, lo, hi):
        r = runs[kind]
        w = (r["t"] > lo) & (r["t"] < hi * info["t_drop_" + kind])
        return float(np.polyfit(r["t"][w], 1 / r["u"]["322"][w], 1)[0])
    info["ann_slope_ratio_ranges"] = [[lo, hi, slope("N8kerr_all", lo, hi) / slope("N8", lo, hi)] for lo, hi in ((1e5, 0.5), (1e7, 0.8), (1e6, 0.2))]
    ta, tb = info["t_drop_N8"], info["t_drop_N8kerr_all"]
    if ta and tb:
        info["ratio"] = ta / tb
        a1.annotate("", xy=(tb, mid), xytext=(ta, mid), arrowprops=dict(arrowstyle="->", color="0.25", lw=1, shrinkA=5, shrinkB=5))
        a1.text(np.sqrt(ta * tb), mid + 0.02, "%.1f times earlier" % (ta / tb), ha="center", va="bottom", fontsize=9, color="0.2")
    a1.set_ylabel("BH spin")
    a1.set_ylim(lo - 0.1, 1.0)
    a1.legend(frameon=False, loc="upper right", fontsize=9)
    a1.set_title(r"$M = %.0f\,M_\odot$,  $\alpha = %.2f$,  $f = 10^{%.1f}$ GeV,  initial spin %.2f" % (pt["M"], pt["alpha"], info["log10_f"], pt["chi0"]), fontsize=10)

    a2.set_yscale("log")
    a2.set_ylim(1e-7, 1)
    a2.set_ylabel(r"cloud occupation  $N / (G M_0^2)$")
    a2.set_xlabel("BH age (yr)")
    a2.set_xscale("log")
    a2.set_xlim(T0, T1)
    from matplotlib.lines import Line2D
    a2.legend(handles=[Line2D([], [], color="0.2", lw=2, ls=ls, label=name) for _, name, ls in LEVELS], frameon=False, loc="lower left", fontsize=9, handlelength=3)
    fig.align_ylabels()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, "e41_mechanism." + ext), dpi=200, bbox_inches="tight")
    json.dump(info, open(os.path.join(OUT, "e41_mechanism.json"), "w"), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
