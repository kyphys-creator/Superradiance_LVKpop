"""E31(2026-11-29): 公開コードが解ける点で、このノートの解き手が止まる原因の調べ。

E30 で、表に値のない年齢(印 3)の 84% を、Witte & Mummery の公開コードは 1 点 1 分以内で解いていた(f >= 1e14 GeV)。
同じ点(10 Msun、初期スピン 0.9)を、このノートの本番の解き手でじかに解き、止まる所の雲を公開コードの解と見比べる。

  ours  : 本番と同じ運動論(alpha 0.119--0.203 は 10 準位、ほかは 8 準位。reftab8._system)を kinn.evolveN_avg で解く
          (本番の既定の設定、上限は引数)。解と、解き手の記録(trace)を out/work/e31/<tag>.npz・.json に置く。
          4 番目の引数 both・table・spin は、率を公開コードが解に使うものに合わせた運動論(WMCorr。原因の切り分け)。
  plus  : 本番の運動論に準位(766 など)とその過程を足して解く(補正なしの粗い版。system_plus)。procs は足した過程の一覧。
  look  : 止まる所の前後の雲を、公開コードの解(Refs/code/wm_runs)と並べる。

  plain : ours の解の途中の状態から、平均を使わない素の解法で解く(床つきも)。show で並べる。

実行: cd research && ~/miniforge3/bin/python3 calc/e31_stall.py ours <alpha> <log10 f> [上限] [both | table | spin] | look <alpha> <log10 f>
      | plain <alpha> <log10 f> <始める年齢> <長さ [yr]> [上限] [名前] [解法 | -] [床] | show <alpha> <log10 f> <名前>
      | procs <alpha> 766[,988] | plus <alpha> <log10 f> <上限> 766[,988]
"""
import glob
import json
import os
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
warnings.simplefilter("ignore")
OUT = os.path.join(HERE, "out", "work", "e31")
RUNS = os.path.join(HERE, "..", "..", "Refs", "code", "wm_runs")
GNEW = 7484169213.942707                # 公開コードの G [1/(Msun eV)]。alpha = GNEW M mu
M, CHI0 = 10.0, 0.9


def tag(alpha, lf, extra=""):
    return "a%g_f1e%g%s" % (alpha, lf, extra)


def levels_for(alpha):
    return 10 if 0.119 <= alpha <= 0.203 else 8


class WMCorr:
    """このノートの補正 C(alpha, chi) を、公開コードが解に使う率に合わせて置き換える(原因の切り分け用)。
    公開コードの率は 表(alpha。スピン 0.95、2026 年 8--9 月の計算) x r+(chi)/r+(0.95) x R(alpha, chi)。R はスピンへの依存の表
    (行のある過程だけ。ない過程は 1)。このノートの形 kappa alpha^q r+(chi) C に直すと C = C_wm(alpha) R(alpha, chi)、
    C_wm = 表 / (kappa alpha^q r+(0.95))。8 準位の 74 過程だけを置き換える(311・522 の過程は、このノートのまま)。
    mode: "both" = 上のとおり。"table" = 表の差だけ(スピンへの依存はこのノート): C(alpha, chi) C_wm(alpha) / C(alpha, 0.95)。
          "spin" = スピンへの依存だけ公開コード流(率の大きさはこのノート): C(alpha, 0.95) R(alpha, chi)。
    地平線と無限遠の割合は、このノートのものを使う。公開コードの表の範囲(alpha 0.03 から過程ごとの上端)の外は、このノートのまま。"""

    def __init__(self, base, mode="both"):
        self.base, self.mode = base, mode
        self.names = [str(n) for n in base.names]
        P = len(self.names)
        pos = {n: q for q, n in enumerate(self.names)}
        d = json.load(open(os.path.join(HERE, "out", "work", "e30_rates_full.json")))["si"]["processes"]
        self.AG = np.geomspace(0.03, 0.52, 600)
        self.lnC = np.zeros((P, len(self.AG)))
        self.has = np.zeros(P, bool)
        self.amax = np.zeros(P)
        for pr in d:
            q = pos[pr["name"]]
            a, c = np.array(pr["alpha"]), np.array(pr["wm_over_leading"])
            self.has[q], self.amax[q] = True, a.max()
            self.lnC[q] = np.interp(np.log(self.AG), np.log(a), np.log(c))
        # スピンへの依存の表(公開コード)。行のない過程は R = 1
        self.SG = None
        rows = {}
        fn = os.path.join(HERE, "..", "..", "Refs", "code", "wm_extract", "rates8", "spin_table_v1.txt")
        for ln in open(fn):
            w = ln.split()
            if not w:
                continue
            if w[0] == "#":
                if len(w) > 2 and w[1] == "spins":
                    self.SG = np.array([float(x) for x in w[2:]])
                continue
            key = "%sx%s->%s" % tuple(x.replace("-", "") for x in w[:3])
            if key in pos and len(w[0]) <= 5 and len(w[1]) <= 5 and len(w[2]) <= 5:
                rows.setdefault(pos[key], []).append((float(w[4]), [float(x) for x in w[6:6 + len(self.SG)]]))
        self.lnR = np.zeros((P, len(self.AG), len(self.SG)))
        self.n_spin_rows = len(rows)
        for q, rr in rows.items():
            rr.sort()
            a = np.array([x[0] for x in rr])
            v = np.array([x[1] for x in rr])
            for j in range(len(self.SG)):
                self.lnR[q, :, j] = np.interp(self.AG, a, v[:, j])

    def _at(self, alpha, chi):
        x = np.log(min(max(alpha, self.AG[0]), self.AG[-1]))
        k = min(int(np.searchsorted(np.log(self.AG), x)) - 1, len(self.AG) - 2)
        k = max(k, 0)
        w = (x - np.log(self.AG[k])) / (np.log(self.AG[k + 1]) - np.log(self.AG[k]))
        c = min(max(chi, self.SG[0]), self.SG[-1])
        j = min(max(int(np.searchsorted(self.SG, c)) - 1, 0), len(self.SG) - 2)
        u = (c - self.SG[j]) / (self.SG[j + 1] - self.SG[j])
        lnC = (1 - w) * self.lnC[:, k] + w * self.lnC[:, k + 1]
        lnR = (1 - w) * ((1 - u) * self.lnR[:, k, j] + u * self.lnR[:, k, j + 1]) + w * ((1 - u) * self.lnR[:, k + 1, j] + u * self.lnR[:, k + 1, j + 1])
        return np.exp(lnC), np.exp(lnR)

    def __call__(self, alpha, chi):
        ci, ch = self.base(alpha, chi)
        tot = ci + ch
        cw, r = self._at(alpha, chi)
        use = self.has & (alpha <= self.amax) & (alpha >= 0.03)
        if self.mode == "both":
            new = cw * r
        else:
            c95 = sum(self.base(alpha, 0.95))
            new = c95 * r if self.mode == "spin" else tot * np.where(c95 != 0, cw / np.where(c95 != 0, c95, 1.0), 1.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            fH = np.where(tot != 0, ch / np.where(tot != 0, tot, 1.0), 0.0)
        ci, ch = ci.copy(), ch.copy()
        ci[use] = new[use] * (1 - fH[use])
        ch[use] = new[use] * fH[use]
        return ci, ch

    def tau(self, alpha, chi):
        return self.base.tau(alpha, chi)


def system_for(alpha, rates=""):
    """本番の運動論(rates = "")か、率を公開コードに合わせたもの(rates = "both" | "table" | "spin")。"""
    import kinn
    import reftab8 as R
    s0 = R._system(levels_for(alpha))
    if not rates:
        return s0
    return kinn.System(s0.levels, s0.procs, corr=WMCorr(s0.corr, rates))


class _CorrPlus:
    """本番の補正に、足した準位の過程(補正なし: 無限遠へ出る過程は C_inf = 1、BH が吸う過程は C_H = 1)を並べる。"""

    def __init__(self, base, new_names, new_bh):
        self.base = base
        self.names = [str(n) for n in base.names] + list(new_names)
        self.ci = np.where(new_bh, 0.0, 1.0)
        self.ch = np.where(new_bh, 1.0, 0.0)

    def __call__(self, alpha, chi):
        ci, ch = self.base(alpha, chi)
        return np.concatenate([ci, self.ci]), np.concatenate([ch, self.ch])

    def tau(self, alpha, chi):
        return np.concatenate([self.base.tau(alpha, chi), np.full(len(self.ci), np.nan)])


def _job(ijk):
    import kinn
    return kinn._proc_job(ijk)


def system_plus(alpha, extra=((7, 6, 6),), nproc=10):
    """本番の運動論に、準位 extra(既定は 766)と、それが関わる過程を足したもの(原因の確かめ用の粗い版)。
    足す過程は、主要項で 0 でないもの全部(hyd.py、kinn._proc_job と同じ規則)。相対論的な補正は入れない(C = 1)。
    足した準位の超放射の率は解析式(sr.gamma_over_mu)。過程の係数は out/work/e31/procs_<準位>.json に置く。"""
    import kinn
    import reftab8 as R
    import sr
    from multiprocessing import Pool
    s0 = R._system(levels_for(alpha))
    base = [tuple(l) for l in s0.levels]
    extra = [tuple(x) for x in extra]
    levels = base + extra
    nb = len(base)
    os.makedirs(OUT, exist_ok=True)
    cache_fn = os.path.join(OUT, "procs_%s_L%d.json" % ("_".join(kinn.name(x) for x in extra), nb))
    if os.path.exists(cache_fn):
        cache = json.load(open(cache_fn))
    else:
        keys = [(a, b, c) for a in range(len(levels)) for b in range(a, len(levels)) for c in range(len(levels)) if c not in (a, b) and max(a, b, c) >= nb]
        t0 = time.time()
        with Pool(nproc) as pool:
            res = pool.map(_job, [(levels[a], levels[b], levels[c]) for a, b, c in keys], chunksize=1)
        cache = {}
        for (a, b, c), ((i, j, k), kap, kind, n) in zip(keys, res):
            cache["%d,%d,%d" % (a, b, c)] = dict(name="%sx%s->%s" % (kinn.name(i), kinn.name(j), kinn.name(k)), kappa=kap, kind=kind, res_n=n)
        json.dump(cache, open(cache_fn, "w"), indent=0)
        print("computed %d triples in %.0f s" % (len(keys), time.time() - t0), flush=True)
    newp = []
    for key, v in cache.items():
        a, b, c = (int(x) for x in key.split(","))
        if v["kind"] is not None and v["kappa"] != 0:
            newp.append(dict(i=a, j=b, k=c, kappa=v["kappa"], kind=v["kind"], res_n=v["res_n"], name=v["name"]))
    procs = list(s0.procs) + [{k: v for k, v in q.items() if k != "name"} for q in newp]
    corr = _CorrPlus(s0.corr, [q["name"] for q in newp], np.array([q["kind"] != "inf" for q in newp]))
    base_set = set(base)

    def srr(al, chi, levs):
        return np.array([sr.gamma_mp_over_mu(al, chi, *lev, sr.NORM_N) if tuple(lev) in base_set else sr.gamma_over_mu(al, chi, *lev, sr.NORM_N) for lev in levs])
    return kinn.System(levels, procs, sr_rate=srr, corr=corr), newp


def run_ours(alpha, lf, cap=2000000, extra="", rates="", plus=None, **kw):
    import kinn
    import reftab8 as R
    import sr
    os.makedirs(OUT, exist_ok=True)
    mu = alpha / (GNEW * M)
    sysN = system_plus(alpha, plus)[0] if plus else system_for(alpha, rates)
    tr = []
    t0 = time.time()
    b = kinn.evolveN_avg(sysN, M, CHI0, mu, 10.0 ** lf, R.TAU_MAX / mu, R.TAU_GRID / mu, max_nfev=cap, trace=tr, **kw)
    secs = time.time() - t0
    chi = kinn.chi_of(b)
    names = ["%d%d%d" % tuple(l) for l in sysN.levels]
    np.savez(os.path.join(OUT, tag(alpha, lf, extra) + ".npz"), t_yr=b.t / sr.YR, y=b.y, chi=chi, avg=b.avg, names=np.array(names), mu=mu)
    ev = {}
    for e in tr:
        ev[e["event"]] = ev.get(e["event"], 0) + 1
    info = dict(alpha=alpha, log10_f=lf, mu_eV=mu, levels=levels_for(alpha), cap=cap, kw={k: str(v) for k, v in kw.items()}, status=int(b.status), nfev=int(b.nfev), njump=int(b.njump),
                nrej=int(b.nrej), nbh=int(b.nbh), n_ages=int(b.y.shape[1]), n_ages_wanted=int(len(R.TAU_GRID)), t_last_yr=float(b.t[-1] / sr.YR) if b.y.shape[1] else None,
                chi_last=float(chi[-1]) if len(chi) else None, secs=secs, message=str(getattr(b, "message", "")), events=ev,
                trace_tail=tr[-12:], first_stall=next((e for e in tr if e["event"] == "stall"), None))
    with open(os.path.join(OUT, tag(alpha, lf, extra) + ".json"), "w") as fo:
        json.dump(info, fo, indent=1, default=float)
    print(json.dumps({k: v for k, v in info.items() if k not in ("trace_tail",)}, default=float), flush=True)
    return info


def load_wm(alpha, lf, suffix=""):
    d = os.path.join(RUNS, "M10_c0.9_a%g_f%.0e_N5%s" % (alpha, 10.0 ** lf, suffix))
    g = lambda p: glob.glob(os.path.join(d, p))[0]
    t = np.loadtxt(g("Time_*.dat"))
    a = np.loadtxt(g("Spin_*.dat"))
    md = np.loadtxt(g("Modes_*.dat"))
    st = np.loadtxt(g("States_*.dat"))
    names = ["%d%d%d" % tuple(int(v) for v in r[:3]) for r in md]
    return t, a, names, st


def look(alpha, lf, extra=""):
    import sr
    z = np.load(os.path.join(OUT, tag(alpha, lf, extra) + ".npz"))
    info = json.load(open(os.path.join(OUT, tag(alpha, lf, extra) + ".json")))
    t, y, chi, names = z["t_yr"], z["y"], z["chi"], [str(x) for x in z["names"]]
    N = len(names)
    print("ours: status %d nfev %d njump %d nrej %d nbh %d, ages %d/%d, last t %.3e yr chi %.4f, %.0f s; events %s" % (
        info["status"], info["nfev"], info["njump"], info["nrej"], info["nbh"], info["n_ages"], info["n_ages_wanted"], info["t_last_yr"], info["chi_last"], info["secs"], info["events"]))
    tw, aw, nw, st = load_wm(alpha, lf)
    pos = tw > 0
    # 年齢を間引いて、スピンと主な準位の ln(占有数 / 最大)を並べる
    idx = np.unique(np.round(np.linspace(0, len(t) - 1, 28)).astype(int))
    lnmax = y[:N].max()
    print("  t [yr]     chi ours   chi WM  | ours: ln(n/n_max) of " + " ".join(names) + " | WM: log10 eps of 211 322 433 522 544 766 988")
    for i in idx:
        cw = np.interp(np.log(max(t[i], 1e-30)), np.log(tw[pos]), aw[pos], left=aw[0])
        ew = []
        for nm in ("211", "322", "433", "522", "544", "766", "988"):
            k = nw.index(nm)
            ew.append(np.log10(max(np.interp(np.log(max(t[i], 1e-30)), np.log(tw[pos]), st[k][pos]), 1e-300)))
        print("  %.3e  %.4f    %.4f  | %s | %s" % (t[i], chi[i], cw, " ".join("%7.1f" % (v - lnmax) for v in y[:N, i]), " ".join("%6.1f" % v for v in ew)))


def run_plain(alpha, lf, t_from_yr, span_yr, cap=6000000, extra="", method=None, floor=None, src=""):
    """平均を使わない素の解法で、保存した解(ours の .npz)の年齢 t_from_yr の状態から span_yr だけ解く。
    状態は、その年齢より前で平均の印が 0 の最後の年齢のもの(本当の解の一点)。method を与えるとその解法だけを使う。
    floor: 準位の占有数を 1 個の量子の floor 倍より下に落とさない(公開コードは 1 個で止める。右辺で、床にあって減る準位の変化を 0 にする)。"""
    import kinn
    import reftab8 as R
    import sr
    from scipy.integrate import solve_ivp
    z = np.load(os.path.join(OUT, tag(alpha, lf, src) + ".npz"))
    t, y, avg = z["t_yr"], z["y"], z["avg"]
    i = int(np.flatnonzero((t <= t_from_yr) & (avg == 0))[-1])
    mu = float(z["mu"])
    sysN = R._system(levels_for(alpha))
    N = sysN.nl
    f0 = kinn.make_rhs(sysN, M, mu, 10.0 ** lf)
    lnq = np.log(1.0 / sr.N0)
    if floor is None:
        f = f0
    else:
        lnf = lnq + np.log(floor)

        def f(tt, yy):
            d = f0(tt, yy)
            low = (yy[:N] <= lnf) & (d[:N] < 0)
            d[:N][low] = 0.0
            return d
    te = np.linspace(0.0, span_yr, 4001)[1:] * sr.YR
    t0 = time.time()
    if method is None:
        b = kinn._continue(f, y[:, i].copy(), te, span_yr * sr.YR, N + 2, 1e-8, 1e-12, cap)
        tt, yy, nfev, status = b.t, b.y, getattr(b, "nfev", -1), b.status
    else:
        cnt = [0]

        def fc(a, b_):
            cnt[0] += 1
            if cnt[0] > cap:
                raise RuntimeError("cap")
            return f(a, b_)
        try:
            sol = solve_ivp(fc, (0.0, span_yr * sr.YR), y[:, i].copy(), method=method, rtol=1e-8, atol=1e-12, t_eval=te)
            tt, yy, status = sol.t, sol.y, int(sol.status)
        except RuntimeError:
            tt, yy, status = np.zeros(0), np.zeros((N + 2, 0)), -9
        nfev = cnt[0]
    secs = time.time() - t0
    nm = tag(alpha, lf, "_plain" + extra)
    np.savez(os.path.join(OUT, nm + ".npz"), t_yr=t[i] + tt / sr.YR, y=yy, names=z["names"], mu=mu, t_start=t[i])
    info = dict(alpha=alpha, log10_f=lf, start_yr=float(t[i]), span_yr=span_yr, method=method or "LSODA->Radau->BDF", floor=floor, cap=cap, nfev=int(nfev), status=int(status),
                reached_yr=float(t[i] + (tt[-1] / sr.YR if len(tt) else 0.0)), n_out=int(len(tt)), secs=secs)
    with open(os.path.join(OUT, nm + ".json"), "w") as fo:
        json.dump(info, fo, indent=1)
    print(json.dumps(info), flush=True)


def show(alpha, lf, extra, n=40, keep=("211", "322", "422", "433", "544", "522", "533")):
    """保存した解を、絶対の占有率 eps = n / M^2 とスピンで並べる。"""
    z = np.load(os.path.join(OUT, tag(alpha, lf, extra) + ".npz"))
    t, y, names = z["t_yr"], z["y"], [str(x) for x in z["names"]]
    N = len(names)
    if y.shape[1] == 0:
        print("no output")
        return
    chi = y[N + 1] / y[N] ** 2
    for i in np.unique(np.round(np.linspace(0, len(t) - 1, n)).astype(int)):
        eps = np.exp(y[:N, i]) / y[N, i] ** 2
        print("  t %.5e chi %.4f | log10 eps: %s" % (t[i], chi[i], " ".join("%s %6.1f" % (k, np.log10(max(eps[names.index(k)], 1e-300))) for k in keep if k in names)))


if __name__ == "__main__":
    part = sys.argv[1]
    if part == "plain":
        run_plain(float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), int(float(sys.argv[6])) if len(sys.argv) > 6 else 6000000,
                  extra=sys.argv[7] if len(sys.argv) > 7 else "", method=(sys.argv[8] if len(sys.argv) > 8 and sys.argv[8] != "-" else None),
                  floor=float(sys.argv[9]) if len(sys.argv) > 9 else None)
    elif part == "show":
        show(float(sys.argv[2]), float(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else "")
    elif part == "ours":
        rates = sys.argv[5] if len(sys.argv) > 5 else ""
        run_ours(float(sys.argv[2]), float(sys.argv[3]), int(float(sys.argv[4])) if len(sys.argv) > 4 else 2000000, extra=("_wm" + rates) if rates else "", rates=rates)
    elif part == "plus":
        lv = [tuple(int(c) for c in x) for x in sys.argv[5].split(",")]
        run_ours(float(sys.argv[2]), float(sys.argv[3]), int(float(sys.argv[4])), extra="_plus" + sys.argv[5].replace(",", "_"), plus=lv)
    elif part == "procs":
        sysN, newp = system_plus(float(sys.argv[2]), [tuple(int(c) for c in x) for x in sys.argv[3].split(",")])
        print(len(sysN.levels), "levels,", len(sysN.procs), "processes; new:", len(newp))
        for q in sorted(newp, key=lambda q: -abs(q["kappa"]))[:40]:
            print("  %-16s %-5s kappa %.3e" % (q["name"], q["kind"], q["kappa"]))
    elif part == "look":
        look(float(sys.argv[2]), float(sys.argv[3]))
    else:
        raise SystemExit("part: ours | look | plain | show | plus | procs")
