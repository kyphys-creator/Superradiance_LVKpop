"""E57: 公開コードで進まない節を、自前の運動論(kinn.py、D18 の表の解き手)と比べる(2026-12-06、ユーザー「自前のコードと比べよう」)。

公開コードは、進まない節で雲の準位が振動し続ける(E56 の続きの調べ)。同じ節を自前の 8 準位の運動論で、平均を使わずに(kinn.evolveN、LSODA)
振動の区間まで解き、振動の周期・振れ幅・準位の比・スピンを公開コードの出力(e56_table_pass1.py stuck で残したもの)と比べる。
  own <節> <t0 年> <t1 年> [点の数]   : 自前の運動論で t1 まで解き、[t0, t1] の解を out/work/e57_own_<節>.npz に保存
  cmp <節> <公開コードの出力のフォルダ> : 同じ時刻の窓で比べる(出力 out/e57.json)
  sr <節> <公開コードの出力のフォルダ>  : 窓の中のスピンと alpha で、超放射の率と振動数を SuperRad(m = 1, 2 のいちばん育つ準位)・自前の連分数法と比べる
  where <1 回目の結果のフォルダ>      : 1 回目(E56)で上限に当たった節を「進まない節」(届いた mu T < 1e-3)と「遅い節」に分け、alpha・f・初期スピンごとの割合と、
                                        届いた時刻を年に直したときに BH の年齢に届かない節の割合を出す
  osc <歩みの記録つきの出力> <制限を切った出力> : 進まない節の出力(e56_table_pass1.py stuck)から、振動する準位・周期・振れ幅・歩みを縛る準位を数え、
                                        育つ準位の歩み制限を切った実行(NL_DT_EFOLD=0)と届いた時刻を比べる
節は p,ia,js,kf,il をコンマでつないで渡す。実行: research/calc から。SuperRad は Refs/code/superrad_pkg(git に入れない)。値は写さない(比だけ)。
"""
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out")
import kinn  # noqa: E402
import reftab8 as R  # noqa: E402
import sr  # noqa: E402

SHOW = [(2, 1, 1), (3, 2, 2), (4, 2, 2), (4, 3, 3), (5, 4, 4)]


def tag(key):
    return "p%d_a%d_s%d_f%d_m%d" % tuple(key)


def part_own(key, t0, t1, n=4000):
    a, sig, f, M, cs, chi0 = R.node_params(*key)
    mu = a / sr.alpha_of(M, 1.0)
    te = np.linspace(t0, t1, n)
    w0 = time.time()
    b = kinn.evolveN(R._system(8), M, chi0, mu, f, t1, te, max_nfev=50000000)
    p = os.path.join(OUT, "work", "e57_own_%s.npz" % tag(key))
    np.savez(p, t=np.asarray(b.t) / sr.YR, y=b.y, status=b.status, secs=time.time() - w0, levels=np.array(kinn.LEVELS8), alpha=a, f=f, M=M, chi0=chi0, mu=mu)
    print("status", b.status, "points", b.y.shape[1], "of", n, "secs %.0f" % (time.time() - w0), "->", p)


def read_wm(d):
    tf = glob.glob(os.path.join(d, "Time_*.dat"))[0]
    bn = os.path.basename(tf)[5:]
    t = np.loadtxt(tf)
    S = np.loadtxt(os.path.join(d, "States_" + bn))
    if S.shape[0] == len(t):
        S = S.T
    modes = [tuple(int(float(x)) for x in ln.split()[:3]) for ln in open(os.path.join(d, "Modes_" + bn)) if ln.strip()]
    return t, S, np.loadtxt(os.path.join(d, "Spin_" + bn)), np.loadtxt(os.path.join(d, "MassBH_" + bn)), modes


def osc(t, x):
    """窓の中の振動: 山の数、周期の中央値、ln の振れ幅、ln の平均。"""
    pk = [i for i in range(1, len(x) - 1) if x[i] > x[i - 1] and x[i] >= x[i + 1] and x[i] - x.min() > 0.5 * (x.max() - x.min())]
    per = float(np.median(np.diff(t[pk]))) if len(pk) > 2 else None
    return dict(peaks=len(pk), period_yr=per, ln_range=float(x.max() - x.min()), ln_mean=float(np.trapezoid(x, t) / (t[-1] - t[0])))


def part_cmp(key, d):
    z = np.load(os.path.join(OUT, "work", "e57_own_%s.npz" % tag(key)))
    to, yo = z["t"], z["y"]
    N = yo.shape[0] - 2
    tw, S, spw, mw, modes = read_wm(d)
    res = dict(key=list(key), alpha=float(z["alpha"]), log10_f=float(np.log10(z["f"])), M=float(z["M"]), own_status=int(z["status"]), own_secs=float(z["secs"]), own_window=[float(to[0]), float(to[-1])],
               wm_window=[float(tw[0]), float(tw[-1])], levels={})
    lo, hi = max(to[0], tw[0]), min(to[-1], tw[-1])
    res["common_window"] = [float(lo), float(hi)]
    mo, mwi = (to >= lo) & (to <= hi), (tw >= lo) & (tw <= hi)
    chio = yo[N + 1] / yo[N] ** 2
    res["spin"] = dict(own=[float(chio[mo][0]), float(chio[mo][-1])], wm=[float(spw[mwi][0]), float(spw[mwi][-1])])
    res["mass_ratio"] = dict(own=float(yo[N][mo][-1] / z["M"]), wm=float(mw[mwi][-1] / z["M"]))
    i211o, i211w = kinn.LEVELS8.index((2, 1, 1)), modes.index((2, 1, 1))
    for lev in SHOW:
        io, iw = kinn.LEVELS8.index(lev), modes.index(lev)
        xo, xw = yo[io][mo], np.log(np.maximum(S[iw][mwi], 1e-300))
        a_, b_ = osc(to[mo], xo), osc(tw[mwi], xw)
        ro = osc(to[mo], xo - yo[i211o][mo])["ln_mean"]
        rw = osc(tw[mwi], xw - np.log(np.maximum(S[i211w][mwi], 1e-300)))["ln_mean"]
        res["levels"]["%d%d%d" % lev] = dict(own=a_, wm=b_, ln_ratio_to_211=dict(own=ro, wm=rw))
        print("%d%d%d" % lev, "own: peaks %d period %s ln-range %.2f | wm: peaks %d period %s ln-range %.2f | <ln n/n211> own %.2f wm %.2f" % (
            a_["peaks"], a_["period_yr"] and "%.0f" % a_["period_yr"], a_["ln_range"], b_["peaks"], b_["period_yr"] and "%.0f" % b_["period_yr"], b_["ln_range"], ro, rw))
    # 公開コードで大きい準位のうち、自前の 8 準位にないもの
    big = np.argsort(-S[:, mwi].max(1))[:12]
    res["wm_top_levels"] = [dict(level="%d%d%d" % modes[i] if max(modes[i]) < 10 else "-".join(map(str, modes[i])), in_own=modes[i] in kinn.LEVELS8, max_over_211=float(S[i, mwi].max() / S[i211w, mwi].max())) for i in big]
    print("spin own %.7f -> %.7f | wm %.7f -> %.7f" % (*res["spin"]["own"], *res["spin"]["wm"]), "| M/M0 own %.6f wm %.6f" % (res["mass_ratio"]["own"], res["mass_ratio"]["wm"]))
    print("wm top levels:", [(r["level"], r["in_own"], "%.2g" % r["max_over_211"]) for r in res["wm_top_levels"]])
    p = os.path.join(OUT, "e57.json")
    dd = json.load(open(p)) if os.path.exists(p) else {}
    dd["cmp_" + tag(key)] = res
    json.dump(dd, open(p, "w"), indent=1, ensure_ascii=False)


def part_sr(key, d):
    """超放射の振動数と率: SuperRad(m = 1, 2 のいちばん育つ準位 211・322)と、自前の連分数法(leaver.bound_state_mp)・自前の表(sr.gamma_mp_over_mu)。
    点は、節の alpha と公開コードの窓のスピン、それに alpha とスピンの小さな格子。値は書かず、比だけを残す。"""
    sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "Refs", "code", "superrad_pkg")))
    import warnings
    warnings.simplefilter("ignore")
    from superrad.rel_sca_cloud import RelScalar
    import leaver
    S = RelScalar()
    a0 = float(R.node_params(*key)[0])
    chi_w = float(read_wm(d)[2][-1])
    pts = [(a0, chi_w, "node")] + [(al, ch, "grid") for al in (0.1, 0.2, 0.3, 0.4, 0.5) for ch in (0.7, 0.9, 0.99)]
    rows = []
    for al, ch, kind in pts:
        for (n, l, m) in ((2, 1, 1), (3, 2, 2)):
            w = complex(leaver.bound_state_mp(al, ch, n, l, m))
            if w.imag <= 0:
                continue                                    # 超放射しない点は比べない
            wr_s, wi_s = float(S.omega_real(m, al, ch, 0)), float(S.omega_imag(m, al, ch))
            if not (np.isfinite(wr_s) and np.isfinite(wi_s) and wi_s > 0):
                continue
            g_tab = al * sr.gamma_mp_over_mu(al, ch, n, l, m, norm=1.0)
            rows.append(dict(kind=kind, alpha=al, chi=ch, level="%d%d%d" % (n, l, m), dwr_superrad_over_leaver=wr_s / w.real - 1.0, wi_superrad_over_leaver=wi_s / w.imag,
                             wi_table_over_leaver=g_tab / w.imag))
            print("%-4s alpha %.3f chi %.4f %d%d%d  Re: SuperRad/Leaver - 1 = %+.1e   Im: SuperRad/Leaver = %.4f   table/Leaver = %.4f" % (kind, al, ch, n, l, m, rows[-1]["dwr_superrad_over_leaver"],
                  rows[-1]["wi_superrad_over_leaver"], rows[-1]["wi_table_over_leaver"]))
    r = np.array([x["wi_superrad_over_leaver"] for x in rows])
    res = dict(rows=rows, n=len(rows), wi_ratio_min=float(r.min()), wi_ratio_max=float(r.max()), dwr_max=float(max(abs(x["dwr_superrad_over_leaver"]) for x in rows)))
    print("points", len(rows), "Im ratio %.4f .. %.4f" % (r.min(), r.max()), "max |dRe| %.1e" % res["dwr_max"])
    _save("superrad", res)


def _save(name, res):
    p = os.path.join(OUT, "e57.json")
    dd = json.load(open(p)) if os.path.exists(p) else {}
    dd[name] = res
    json.dump(dd, open(p, "w"), indent=1, ensure_ascii=False)


def part_where(d):
    import e56_table_pass1 as E56
    k, s, t, c, caps, _ = E56.read_nodes(d)
    al, lf = R.A_NODES[k[:, 1]], R.LF_NODES[k[:, 3]]
    w = s == 1
    stuck, slow = w & (t < 1e-3), w & (t >= 1e-3)
    ae, fe = [0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.51], [8, 10, 12, 14, 16, 18, 20.6]
    grid = lambda m: [[float(m[(al >= a0) & (al < a1) & (lf >= f0) & (lf < f1)].mean()) for f0, f1 in zip(fe[:-1], fe[1:])] for a0, a1 in zip(ae[:-1], ae[1:])]  # noqa: E731
    cache = {}
    def chi0_of(a):
        q = (int(a[0]), int(a[1]), int(a[2]))
        if q not in cache:
            cache[q] = R.node_params(q[0], q[1], q[2], 0, 0)[5]
        return cache[q]
    chi0 = np.array([chi0_of(a) for a in k])
    ce = [0, 0.3, 0.5, 0.7, 0.9, 1.01]
    res = dict(n_wall=int(w.sum()), n_stuck=int(stuck.sum()), n_slow=int(slow.sum()), alpha_edges=ae, log10f_edges=fe, stuck_frac=grid(stuck), slow_frac=grid(slow),
               by_chi0=[dict(lo=a, hi=b, nodes=int(((chi0 >= a) & (chi0 < b)).sum()), stuck=float(stuck[(chi0 >= a) & (chi0 < b)].mean()), slow=float(slow[(chi0 >= a) & (chi0 < b)].mean())) for a, b in zip(ce[:-1], ce[1:])],
               by_piece=[dict(piece=int(p_), stuck=float(stuck[k[:, 0] == p_].mean()), slow=float(slow[k[:, 0] == p_].mean())) for p_ in R.PIECES],
               by_M=[dict(M=float(R.M_NODES[i]), stuck=float(stuck[k[:, 4] == i].mean()), slow=float(slow[k[:, 4] == i].mean())) for i in (0, 1)],
               stuck_log10tau_hist=dict(edges=[-17, -12, -10, -8, -6, -4, -3], counts=[int(x) for x in np.histogram(np.log10(np.maximum(t[stuck], 1e-17)), bins=[-17, -12, -10, -8, -6, -4, -3])[0]]))
    # 届いた時刻を年に直す: 年 = tau G M / alpha(G は alpha = G M mu の係数。M は太陽質量、mu は eV)
    g = sr.alpha_of(1.0, 1.0)                      # alpha = g M mu
    sel = (al >= 0.03) & (lf < 18)
    yrs = []
    for M in (10.0, 30.0, 80.0):
        T = np.where(w, t * g * M / al, np.inf)
        for age in (1e7, 1e8, 1e9, 1e10):
            yrs.append(dict(M=M, age=age, all=float((T[sel] < age).mean()), by_log10f=[float((T[sel & (lf >= f0) & (lf < f1)] < age).mean()) for f0, f1 in zip(fe[:-2], fe[1:-1])]))
    res["not_reaching_age"] = dict(selection="alpha >= 0.03, log10 f < 18", nodes=int(sel.sum()), rows=yrs)
    _save("where", res)
    print("wall", res["n_wall"], "stuck", res["n_stuck"], "slow", res["n_slow"])
    for nm in ("stuck_frac", "slow_frac"):
        print(nm, "rows alpha", ae, "cols log10f", fe)
        for r in res[nm]:
            print("  " + " ".join("%5.1f" % (100 * x) for x in r))
    print("chi0:", [(r["lo"], r["hi"], "%.1f/%.1f" % (100 * r["stuck"], 100 * r["slow"])) for r in res["by_chi0"]])
    print("piece:", [(r["piece"], "%.1f/%.1f" % (100 * r["stuck"], 100 * r["slow"])) for r in res["by_piece"]], "M:", [(r["M"], "%.1f/%.1f" % (100 * r["stuck"], 100 * r["slow"])) for r in res["by_M"]])
    for r in yrs:
        print("M %g age %.0e: %.1f%%  by f" % (r["M"], r["age"], 100 * r["all"]), ["%.1f" % (100 * x) for x in r["by_log10f"]])


def _last_progress(logp):
    import re
    rows = re.findall(r"progress: wall ([0-9.]+) h  t = ([0-9.e+-]+) of ([0-9.e+-]+) .*?spin = ([0-9.e+-]+).*?steps = (\d+)", open(logp, errors="replace").read())
    return [(float(a), float(b), float(c_), float(d_), int(e)) for a, b, c_, d_, e in rows]


def part_osc(d1, d0):
    import re
    res = []
    for d in sorted(glob.glob(os.path.join(d1, "p*", ""))):
        tg = os.path.basename(os.path.normpath(d))
        t, S, sp, mb, modes = read_wm(d)
        n = min(3000, len(t) - 1)
        tt, X = t[-n:], np.log(np.maximum(S[:, -n:], 1e-300))
        top = np.argsort(-S[:, -n:].max(1))[:8]
        levs = []
        for i in top:
            o = osc(tt, X[i])
            levs.append(dict(level="-".join(map(str, modes[i])), max_occ_over_top=float(S[i, -n:].max() / S[top[0], -n:].max()), ln_range=o["ln_range"], peaks=o["peaks"], period_yr=o["period_yr"]))
        per = [x["period_yr"] for x in levs if x["period_yr"] and x["ln_range"] > 1.0]
        log = open(os.path.join(d, "run.log"), errors="replace").read()
        lim = {}
        for m in re.finditer(r"diag timescale: .*?dt = ([0-9.e+-]+)  tmin = ([0-9.e+-]+) \((.*?)\)  dt/tmin", log):
            lab = m.group(3).replace("(", "").replace(")", "").replace(", ", "-")
            lim.setdefault(lab, [0, 0])
            lim[lab][0] += 1
            lim[lab][1] += float(m.group(1)) / float(m.group(2)) >= 0.05
        pr1 = _last_progress(os.path.join(d, "run.log"))
        pr0 = _last_progress(os.path.join(d0, tg, "run.log")) if os.path.exists(os.path.join(d0, tg, "run.log")) else []
        common = min(len(pr1), len(pr0))
        row = dict(node=tg, t_end_yr=float(t[-1]), t_max_yr=pr1[-1][2] if pr1 else None, window_yr=float(tt[-1] - tt[0]), spin=[float(sp[-n]), float(sp[-1])], levels=levs,
                   period_yr=float(np.median(per)) if per else None, cycles_left=float((pr1[-1][2] - t[-1]) / np.median(per)) if per and pr1 else None,
                   limiters=sorted(([k_, v[0], v[1]] for k_, v in lim.items()), key=lambda x: -x[1])[:6],
                   same_wall=dict(wall_h=pr1[common - 1][0], t_with_limit=pr1[common - 1][1], t_without_limit=pr0[common - 1][1], steps_with=pr1[common - 1][4], steps_without=pr0[common - 1][4]) if common else None)
        res.append(row)
        print("==", tg, "t %.4e of %.3e yr" % (row["t_end_yr"], row["t_max_yr"] or 0), "spin %.9f -> %.9f over %.2e yr" % (row["spin"][0], row["spin"][1], row["window_yr"]),
              "period", row["period_yr"] and "%.3g" % row["period_yr"], "cycles left", row["cycles_left"] and "%.1e" % row["cycles_left"])
        print("   levels:", [(x["level"], "%.2g" % x["max_occ_over_top"], "%.1f" % x["ln_range"], x["peaks"]) for x in levs])
        print("   limiters:", row["limiters"])
        if row["same_wall"]:
            q = row["same_wall"]
            print("   at wall %.2f h: t with limit %.6e, without %.6e (ratio %.4f), steps %d / %d" % (q["wall_h"], q["t_with_limit"], q["t_without_limit"], q["t_without_limit"] / q["t_with_limit"], q["steps_with"], q["steps_without"]))
    _save("osc", res)


if __name__ == "__main__":
    a = sys.argv[1:]
    key = tuple(int(x) for x in a[1].split(",")) if len(a) > 1 and a[0] in ("own", "cmp", "sr") else None
    if a and a[0] == "own":
        part_own(key, float(a[2]), float(a[3]), int(a[4]) if len(a) > 4 else 4000)
    elif a and a[0] == "cmp":
        part_cmp(key, a[2])
    elif a and a[0] == "sr":
        part_sr(key, a[2])
    elif a and a[0] == "where":
        part_where(a[1])
    elif a and a[0] == "osc":
        part_osc(a[1], a[2])
    else:
        print(__doc__)
