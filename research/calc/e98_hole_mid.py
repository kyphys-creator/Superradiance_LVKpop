"""E98: 穴(印 5)の点で、両端の中点を値として返したら、直接解いた解とどれだけ違うか(2026-12-25)。新しく解く履歴はない。

  ~/miniforge3/bin/python3 e98_hole_mid.py     -> out/e98_hole_mid.json・.pdf・.png
直接解いた解は E85 の照合の 480 点(out/work/wm_offnode の A・B・C。うち時間の上限で止まった点は使えない)。
点ごとに mu T の 300 の年齢(E85 と同じ)で単体版(share/chi_sr8)を呼び、印 5 の年齢で、
  幅 w = 上の端 - 下の端、中点 m = (上 + 下)/2、直接の解 d
を比べる。誤差は E85 と同じ決まり(年齢を ±2% の内でずらした最小)と、ずらさない値の両方。
注意: A と B は印 5 の規則を決めるのに使った点である(C が規則を決めたあとに選んだ点)。組ごとにも数を出す。
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "share", "chi_sr8"))
import wmtab  # noqa: E402
from chi_sr8 import ChiSR8  # noqa: E402

OUT = os.path.join(HERE, "out", "work", "wm_offnode")
TAUS = np.logspace(-9, np.log10(0.13), 300)
CUTS = [0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 1.0]
TARGET = 0.03


def collect():
    m = ChiSR8(os.path.join(HERE, "..", "..", "share", "chi_sr8", "chi_sr8_tables.npz"))
    rec = []
    info = {}
    for name in ("A", "B", "C"):
        d = os.path.join(OUT, name)
        pts = np.load(os.path.join(d, "points.npy"))
        ns = 0
        for j, (M, c0, a, f) in enumerate(pts):
            r = wmtab.read_run(os.path.join(d, "pt%03d" % j))
            if r is None or not r["success"]:
                continue
            ns += 1
            mu = a / (wmtab.GNEW * M)
            n = len(TAUS)
            lo, hi, reg = m.bounds(np.full(n, M), np.full(n, c0), TAUS / mu, np.full(n, mu), np.full(n, f))
            f5 = reg == 5
            if not f5.any():
                continue
            lt = np.log(r["t"] * mu)
            x = np.log(TAUS)
            dirc = lambda y: np.interp(y, lt, r["chi"], left=c0)  # noqa: E731
            mid = 0.5 * (lo + hi)
            ds = np.array([dirc(x + s) for s in np.linspace(-0.02, 0.02, 9)])
            err = np.min(np.abs(mid - ds), axis=0)
            plain = np.abs(mid - dirc(x))
            dd = dirc(x)
            out_of = np.maximum(np.maximum(lo - ds.max(0), ds.min(0) - hi), 0.0)      # 直接の解(±2% の内)が両端の外に出る量
            for k in np.flatnonzero(f5):
                rec.append((ord(name), j, a, np.log10(f), c0, TAUS[k], hi[k] - lo[k], err[k], plain[k], out_of[k], dd[k]))
        info[name] = dict(points=int(len(pts)), solved=ns)
    return np.array(rec), info


def summarize(R):
    w, err, plain, outb = R[:, 6], R[:, 7], R[:, 8], R[:, 9]
    rows = []
    lo = 0.0
    for c in CUTS:
        s = (w > lo) & (w <= c)
        if s.any():
            rows.append(dict(width=[lo, c], n=int(s.sum()), share=float(s.mean()), err_median=float(np.median(err[s])), err_q90=float(np.quantile(err[s], 0.9)), err_q99=float(np.quantile(err[s], 0.99)),
                             err_max=float(err[s].max()), share_err_above_target=float(np.mean(err[s] > TARGET)), plain_max=float(plain[s].max()), share_direct_outside_bounds=float(np.mean(outb[s] > 1e-3)),
                             max_outside=float(outb[s].max())))
        lo = c
    cum = []
    for c in CUTS[:-1]:
        s = w <= c
        cum.append(dict(width_le=c, n=int(s.sum()), share=float(s.mean()), err_q99=float(np.quantile(err[s], 0.99)) if s.any() else None, err_max=float(err[s].max()) if s.any() else None,
                        n_err_above_target=int((err[s] > TARGET).sum()), points_with_err_above_target=int(len({(a, b) for a, b in R[s & (err > TARGET)][:, :2]}))))
    return dict(n=int(len(w)), by_width=rows, cumulative=cum, share_direct_outside_bounds=float(np.mean(outb > 1e-3)), max_outside=float(outb.max()))


def main():
    R, info = collect()
    np.save(os.path.join(HERE, "out", "work", "e98_rec.npy"), R)
    out = dict(sets=info, target=TARGET, all=summarize(R))
    for name in ("A", "B", "C"):
        s = R[:, 0] == ord(name)
        out[name] = summarize(R[s]) if s.any() else None
    # 幅が狭いのに外れる年齢: どこか
    bad = R[(R[:, 6] <= TARGET) & (R[:, 7] > TARGET)]
    out["narrow_but_wrong"] = [dict(set=chr(int(b[0])), j=int(b[1]), alpha=float(b[2]), log10f=float(b[3]), chi0=float(b[4]), tau=float(b[5]), width=float(b[6]), err=float(b[7])) for b in bad[np.argsort(-bad[:, 7])][:12]]
    json.dump(out, open(os.path.join(HERE, "out", "e98_hole_mid.json"), "w"), indent=1)
    for key in ("all", "A", "B", "C"):
        o = out[key]
        print(key, "n", o["n"], "direct outside bounds", round(o["share_direct_outside_bounds"], 4), "max", round(o["max_outside"], 3))
        for r in o["cumulative"]:
            if not r["n"]:
                continue
            print("   w<=%.3f n %6d share %.3f q99 %.4f max %.4f  above-target ages %d (points %d)" % (r["width_le"], r["n"], r["share"], r["err_q99"], r["err_max"], r["n_err_above_target"], r["points_with_err_above_target"]))
    print(out["narrow_but_wrong"][:6])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(3.8, 3.0), constrained_layout=True)
    ax.plot(np.maximum(R[:, 6], 1e-4), np.maximum(R[:, 7], 1e-5), ".", ms=1.5, color="#08306b", alpha=0.35, rasterized=True)
    xx = np.logspace(-4, 0, 50)
    ax.plot(xx, 0.5 * xx, color="0.4", lw=0.8, ls="--")
    ax.axhline(TARGET, color="0.4", lw=0.8, ls=":")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1e-4, 1); ax.set_ylim(1e-5, 1)
    ax.set_xlabel("width of the bounds"); ax.set_ylabel("|midpoint - direct solution|")
    ax.text(2e-4, 0.5 * 2e-4 * 1.6, "half width", fontsize=7, color="0.3", rotation=38)
    ax.text(1.2e-4, TARGET * 1.2, "0.03", fontsize=7, color="0.3")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, "out", "e98_hole_mid." + ext), dpi=200)


if __name__ == "__main__":
    main()
