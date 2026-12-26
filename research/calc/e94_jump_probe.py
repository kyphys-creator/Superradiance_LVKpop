"""E94: 表の跳びの 1 か所を、f を細かく刻んで公開コードで直接解く(2026-12-25)。跳びが本当に不連続かを見る。

  ~/miniforge3/bin/python3 e94_jump_probe.py plan [round]     ジョブの一覧を out/work/e94_jump/r<round>/jobs_<i>.tsv に書く
  zsh e94_jump_probe.sh <round> <1 点の上限の秒>              解く(5 本ずつ)
  ~/miniforge3/bin/python3 e94_jump_probe.py analyze          解けた点を全部読んで out/e94_jump_probe.json・.pdf・.png

選んだ所(E93 の調べで、f の軸の跳びがいちばんはっきりしていた所): alpha = 0.2035(表の節)、log10 f = 15.50 と 15.75 の節のあいだ。
表では、2 度目の降下(211 の臨界スピン 0.696 から 322 の臨界スピン 0.390 へ)の時刻が、このあいだで傾向より 1.26 dex 遅くなる
(生まれたスピンの節と M の節によらない)。ここでは M = 30 Msun、生まれたスピン 0.9 で解く(節でない M だが、全部の点を直接解くので補間は入らない)。
round 1: log10 f = 15.25、15.50〜15.75 を 0.025 刻み、16.00。round 2 以降: analyze が出す、いちばん大きい差のある区間を 10 等分。
解き方は表と同じ(公開コード、元の解き方、切り替えなし)。
"""
import json
import os
import sys

import numpy as np

import e39_level_growth as G
import e85_offnode as E85
import reftab8 as R8
import wmtab

OUT = "out/work/e94_jump"
ALPHA = 0.2034985433672342
M = 30.0
CHI0 = 0.9
NPROC = 5
ROUNDS = {1: [15.25] + [round(15.50 + 0.025 * i, 3) for i in range(11)] + [16.0]}


def rounds():
    r = dict(ROUNDS)
    p = os.path.join(OUT, "rounds.json")
    if os.path.exists(p):
        r.update({int(k): v for k, v in json.load(open(p)).items()})
    return r


def plan(rd):
    lfs = rounds()[rd]
    d = os.path.join(OUT, "r%d" % rd)
    os.makedirs(d, exist_ok=True)
    for i in range(NPROC):
        with open(os.path.join(d, "jobs_%d.tsv" % i), "w") as fh:
            for j in range(i, len(lfs), NPROC):
                fh.write("\t".join(E85.args_of(M, CHI0, ALPHA, 10.0 ** lfs[j], os.path.join(d, "lf%.5f" % lfs[j]))) + "\n")
    print("round", rd, len(lfs), "points", lfs)


def analyze():
    c1, c2, c3, _ = (float(x[0]) for x in R8.crit(np.array([ALPHA])))
    mid1 = 0.5 * (CHI0 + c1)
    mid2 = 0.5 * (c1 + c2)
    mu = ALPHA / (wmtab.GNEW * M)
    rows = []
    for rd, lfs in sorted(rounds().items()):
        for lf in lfs:
            d = os.path.join(OUT, "r%d" % rd, "lf%.5f" % lf)
            w = wmtab.read_run(d)
            if w is None:
                rows.append(dict(log10f=lf, round=rd, status="not run"))
                continue
            rr = G.read_run(d)
            ok = rr["t"] > 0
            t, chi = rr["t"][ok], rr["chi"][ok]

            def cross(level):
                b = np.flatnonzero(chi < level)
                return float(t[b[0]]) if len(b) else None
            t1, t2 = cross(mid1), cross(mid2)
            row = dict(log10f=lf, round=rd, status="ok" if w["success"] else "capped", t_end=float(t[-1]), chi_end=float(chi[-1]), t_drop1=t1, t_drop2=t2)
            # 2 度目の降下の直前(0.5 t_drop2。降下がなければ終わりの時刻)に、占有がいちばん大きい準位 4 つ
            tq = 0.5 * t2 if t2 else t[-1]
            occ = sorted(((float(np.interp(tq, t, rr["u"][i][ok])), G.label(k)) for i, k in enumerate(rr["modes"])), reverse=True)[:4]
            row["top_levels_before_drop2"] = [[lab, v] for v, lab in occ]
            rows.append(row)
    rows.sort(key=lambda r: r["log10f"])
    good = [r for r in rows if r.get("t_drop2")]
    out = dict(alpha=ALPHA, M=M, chi0=CHI0, mu_eV=mu, crit_211=c1, crit_322=c2, mid_drop1=mid1, mid_drop2=mid2, tau_max_yr=R8.TAU_MAX / mu, rows=rows)
    if len(good) >= 3:
        lf = np.array([r["log10f"] for r in good])
        l2 = np.log10([r["t_drop2"] for r in good])
        step = np.diff(l2)
        slope = step / np.diff(lf)
        k = int(np.argmax(np.abs(step)))
        out["largest_step"] = dict(between=[float(lf[k]), float(lf[k + 1])], dlog10f=float(lf[k + 1] - lf[k]), step_dex=float(step[k]),
                                   median_slope_elsewhere=float(np.median(np.delete(slope, k))) if len(slope) > 1 else None)
        print("largest step", out["largest_step"])
    json.dump(out, open("out/e94_jump_probe.json", "w"), indent=1)
    if len(good) >= 3:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
        fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.8), constrained_layout=True)
        lo_, hi_ = out["largest_step"]["between"]
        for ax, (x0, x1) in zip(axs, ((15.2, 16.05), (lo_ - 0.0025, hi_ + 0.0025))):
            sel = (lf >= x0) & (lf <= x1)
            ax.plot(lf[sel], 10.0 ** l2[sel], "o", ms=4, color="#08306b")
            ax.set_yscale("log")
            ax.set_xlabel(r"$\log_{10} f$ (GeV)")
            ax.ticklabel_format(axis="x", useOffset=False)
        axs[1].set_xticks([lo_ - 0.002, hi_ + 0.002 - 0.00025])
        axs[1].set_ylim(axs[0].get_ylim())
        axs[0].set_ylabel("time of the second spin-down (yr)")
        axs[0].set_title("node spacing 0.25, probe 0.025", fontsize=9)
        axs[1].set_title("probe 0.0025 and 0.00025", fontsize=9)
        for ext in ("pdf", "png"):
            fig.savefig("out/e94_jump_probe." + ext, dpi=200)
    for r in rows:
        print(r["log10f"], r["round"], r["status"], *(("%.3e" % r[k] if r.get(k) else None) for k in ("t_drop1", "t_drop2")), r.get("chi_end") and round(r["chi_end"], 3),
              [x[0] for x in r.get("top_levels_before_drop2", [])])
    return out


def refine():
    """いちばん大きい差のある区間を 10 等分して、次の round に足す。"""
    out = analyze()
    a, b = out["largest_step"]["between"]
    r = rounds()
    nxt = max(r) + 1
    new = [round(a + (b - a) * i / 10.0, 5) for i in range(1, 10)]
    extra = {str(k): v for k, v in r.items() if k not in ROUNDS}
    extra[str(nxt)] = new
    json.dump(extra, open(os.path.join(OUT, "rounds.json"), "w"))
    plan(nxt)


if __name__ == "__main__":
    if sys.argv[1] == "plan":
        plan(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
    elif sys.argv[1] == "refine":
        refine()
    else:
        analyze()
