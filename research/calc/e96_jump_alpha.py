"""E96: alpha の軸の跳びの 1 か所を、alpha を細かく刻んで公開コードで直接解く(2026-12-25)。E94(f の軸)と同じ調べを、別の帯で。

  ~/miniforge3/bin/python3 e96_jump_alpha.py plan [round]     ジョブの一覧を out/work/e96_jump/r<round>/jobs_<i>.tsv に書く
  zsh e96_jump_alpha.sh <round> <1 点の上限の秒>              解く(5 本ずつ)
  ~/miniforge3/bin/python3 e96_jump_alpha.py refine           いちばん大きい差のある区間を 10 等分して、次の round に足す
  ~/miniforge3/bin/python3 e96_jump_alpha.py analyze          解けた点を全部読んで out/e96_jump_alpha.json・.pdf・.png

選んだ所(表で、alpha の軸の跳びがいちばんはっきりしていた所): alpha = 0.3490 と 0.3818 の節のあいだ、log10 f = 17.75。
表では、2 度目の降下から先の段差の時刻が、このあいだで傾向より 1.6〜1.8 dex 遅くなる(生まれたスピンの節と M の節によらない)。
ここでは M = 30 Msun、生まれたスピン 0.99 で解く(mu は alpha と一緒に変わる)。時刻は mu T(無次元に近い量 [eV yr])で比べる。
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

OUT = "out/work/e96_jump"
A0, A1 = 0.3490, 0.3818
LF = 17.75
M = 30.0
CHI0 = 0.99
NPROC = 5
ROUNDS = {1: [float(x) for x in np.round(np.exp(np.linspace(np.log(A0), np.log(A1), 11)), 6)]}


def rounds():
    r = dict(ROUNDS)
    p = os.path.join(OUT, "rounds.json")
    if os.path.exists(p):
        r.update({int(k): v for k, v in json.load(open(p)).items()})
    return r


def rdir(rd, a):
    return os.path.join(OUT, "r%d" % rd, "a%.8f" % a)


def plan(rd):
    al = rounds()[rd]
    d = os.path.join(OUT, "r%d" % rd)
    os.makedirs(d, exist_ok=True)
    for i in range(NPROC):
        with open(os.path.join(d, "jobs_%d.tsv" % i), "w") as fh:
            for j in range(i, len(al), NPROC):
                fh.write("\t".join(E85.args_of(M, CHI0, al[j], 10.0 ** LF, rdir(rd, al[j]))) + "\n")
    print("round", rd, len(al), "points", al)


def analyze():
    rows = []
    for rd, al in sorted(rounds().items()):
        for a in al:
            d = rdir(rd, a)
            w = wmtab.read_run(d)
            if w is None:
                rows.append(dict(alpha=a, round=rd, status="not run"))
                continue
            c1, c2, c3, _ = (float(x[0]) for x in R8.crit(np.array([a])))
            mu = a / (wmtab.GNEW * M)
            rr = G.read_run(d)
            ok = rr["t"] > 0
            t, chi = rr["t"][ok], rr["chi"][ok]

            def cross(level):
                b = np.flatnonzero(chi < level)
                return float(t[b[0]]) if len(b) else None
            t1, t2, t3 = cross(0.5 * (CHI0 + c1)), cross(0.5 * (c1 + c2)), cross(0.5 * (c2 + c3))
            row = dict(alpha=a, round=rd, status="ok" if w["success"] else "capped", mu_eV=mu, crit_211=c1, crit_322=c2, crit_433=c3, t_end=float(t[-1]), chi_end=float(chi[-1]),
                       t_drop1=t1, t_drop2=t2, t_drop3=t3, tau_drop2=t2 * mu if t2 else None, tau_drop3=t3 * mu if t3 else None)
            tq = 0.5 * t2 if t2 else t[-1]
            occ = sorted(((float(np.interp(tq, t, rr["u"][i][ok])), G.label(k)) for i, k in enumerate(rr["modes"])), reverse=True)[:4]
            row["top_levels_before_drop2"] = [[lab, v] for v, lab in occ]
            rows.append(row)
    rows.sort(key=lambda r: r["alpha"])
    out = dict(log10f=LF, M=M, chi0=CHI0, rows=rows)
    for key in ("tau_drop2", "tau_drop3"):
        good = [r for r in rows if r.get(key)]
        if len(good) >= 3:
            la = np.log10([r["alpha"] for r in good])
            l2 = np.log10([r[key] for r in good])
            step = np.diff(l2)
            k = int(np.argmax(np.abs(step)))
            out["largest_step_" + key] = dict(between=[good[k]["alpha"], good[k + 1]["alpha"]], dlog10alpha=float(la[k + 1] - la[k]), step_dex=float(step[k]),
                                              median_abs_step_elsewhere=float(np.median(np.abs(np.delete(step, k)))) if len(step) > 1 else None)
            print(key, out["largest_step_" + key])
    json.dump(out, open("out/e96_jump_alpha.json", "w"), indent=1)
    for r in rows:
        print("%.8f" % r["alpha"], r["round"], r["status"], *(("%.3e" % r[k] if r.get(k) else None) for k in ("t_drop1", "tau_drop2", "tau_drop3")), r.get("chi_end") and round(r["chi_end"], 3),
              [x[0] for x in r.get("top_levels_before_drop2", [])])
    good = [r for r in rows if r.get("tau_drop2")]
    if len(good) >= 3:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
        fig, ax = plt.subplots(figsize=(3.6, 2.8), constrained_layout=True)
        ax.plot([r["alpha"] for r in good], [r["tau_drop2"] for r in good], "o", ms=4, color="#08306b")
        ax.set_yscale("log")
        ax.set_xlabel(r"$\alpha$")
        ax.set_ylabel(r"$\mu T$ of the second spin-down (eV yr)")
        for ext in ("pdf", "png"):
            fig.savefig("out/e96_jump_alpha." + ext, dpi=200)
    return out


def table_jumps():
    """表で、alpha の軸のはっきりした跳び(両隣の傾きがそろい、0.3 dex を越える準位が 30 以上ある節の組)が、どの節のあいだにあるか。
    それと、率のファイルの alpha の上の端(211 を含む過程 3 つ)。out/e96_table_jumps.json に書く。"""
    import collections
    import glob
    z = np.load("out/work/reftab8_wm_20261218.npz")
    A, LFn, st, und = z["A_NODES"], z["LF_NODES"], z["status_p1"], z["und_p1"]
    ia = np.flatnonzero((A >= 0.24) & (A <= 0.47))
    kf = np.flatnonzero(LFn >= 11.25)
    LT = z["LT_p1"][ia][:, :, kf].astype(float)
    LT = np.where(np.isfinite(LT), LT, np.nan)
    good = ((st == 0) & ~und)[ia][:, :, kf]
    x = np.log(A[ia])
    cnt = collections.Counter()
    for i in range(1, len(ia) - 2):
        sl, sm, sr = ((LT[j] - LT[k]) / (x[j] - x[k]) for k, j in ((i - 1, i), (i, i + 1), (i + 1, i + 2)))
        g = (good[i - 1] & good[i] & good[i + 1] & good[i + 2])[..., None]
        J = np.where(g & (np.abs(sl - sr) * (x[i + 1] - x[i]) < 0.15), (sm - 0.5 * (sl + sr)) * (x[i + 1] - x[i]), np.nan)
        cnt["%.4f-%.4f" % (A[ia[i]], A[ia[i + 1]])] = int(((np.abs(J) > 0.3).sum(-1) >= 30).sum())
    edges = {}
    for f in ("211_211_322_BH", "211_322_433_BH", "211_311_322_BH"):
        p = glob.glob(os.path.join(wmtab.SRC, "rate_sve", f + "_LvrHc_.dat"))
        al = [float(ln.split()[0]) for ln in open(p[0]) if ln.strip() and float(ln.split()[1]) != 0.0]
        edges[f] = max(al)
    out = dict(pairs_with_clean_jump=dict(cnt), total=int(sum(cnt.values())), rate_file_upper_alpha=edges)
    json.dump(out, open("out/e96_table_jumps.json", "w"), indent=1)
    print(out)


def refine(key="tau_drop2"):
    out = analyze()
    a, b = out["largest_step_" + key]["between"]
    r = rounds()
    nxt = max(r) + 1
    new = [float(x) for x in np.round(a + (b - a) * np.arange(1, 10) / 10.0, 8)]
    extra = {str(k): v for k, v in r.items() if k not in ROUNDS}
    extra[str(nxt)] = new
    json.dump(extra, open(os.path.join(OUT, "rounds.json"), "w"))
    plan(nxt)


if __name__ == "__main__":
    if sys.argv[1] == "plan":
        plan(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
    elif sys.argv[1] == "table":
        table_jumps()
    elif sys.argv[1] == "refine":
        refine(*sys.argv[2:])
    else:
        analyze()
