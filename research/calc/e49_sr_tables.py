"""E49: 超放射の表(公開コードの形式: Imag_zeroC_<nlm>.dat、Imag_ergC_pos/neg_<nlm>.npz)を、このノートの連分数法で作る。
準位の取り違えを避けるため、小さい alpha から順に、前の点の答えを手がかりにして進む(alpha の方向は最初のスピンで、スピンの方向は行ごとに)。
  build <nproc> check : n = 8 の l = m の準位(811–877)を、配られている表と同じ格子で作る(確かめ用) -> out/work/e49/tab_check/
  build <nproc> new   : n = 9 の l = m の準位(911–977)を作る -> Refs/code/sr_tables_n9_v1/(git に入れない)
  build <nproc> lm6   : l = m = 6 の列の n = 10–15 の準位を作る(E52。格子は new と同じ) -> Refs/code/sr_tables_lm6/(git に入れない)
  build <nproc> lm6b  : l = m = 6 の列の n = 16–20 の準位を作る(E54。格子は new と同じ) -> Refs/code/sr_tables_lm6b/(git に入れない)
  bands               : n = 8 の準位ごとに、配布分と合う alpha の帯と合わない帯 -> out/e49_bands.json
  compare             : 確かめ用の表を配られている表と全点で比べる。新しい表のまとめも -> out/e49_tables.json
格子(new): alpha は 0.1 から min(0.61 m, 1.2) まで対数で 50 点(0.1 より下は連分数の項が足りず、1.2 より上は節の数が合わない行がある)、スピンは 0.01 から 0.998 まで等間隔で 40 点(811・822・833 の表と同じ形)。
実行: research/calc から。表の値そのものは json に書かない。
"""
import json
import multiprocessing as mp
import os
import sys
import time

import mpmath
import numpy as np
from scipy.optimize import brentq

import leaver
import sr

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
SVE = os.path.join(HERE, "..", "..", "Refs", "code", "wm_zerofix", "src", "rate_sve")
DIRS = dict(check=os.path.join(OUT, "work", "e49", "tab_check"), new=os.path.join(HERE, "..", "..", "Refs", "code", "sr_tables_n9_v1"),
            lm6=os.path.join(HERE, "..", "..", "Refs", "code", "sr_tables_lm6"), lm6b=os.path.join(HERE, "..", "..", "Refs", "code", "sr_tables_lm6b"))
LEVELS = dict(check=[(8, k, k) for k in range(1, 8)], new=[(9, k, k) for k in range(1, 8)], lm6=[(n, 6, 6) for n in range(10, 16)], lm6b=[(n, 6, 6) for n in range(16, 21)])
FLOOR = 1e-100
A_LO, A_HI = 0.01, 0.998


def name(lv):
    return "%d%d%d" % lv if max(lv) < 10 else "%d-%d-%d" % lv          # 公開コードの名前のつけ方(2 桁の数があれば - で区切る)


def hyd(al, lv, a):
    return al * sr.omega_over_mu(al, lv[0], lv[1], lv[2], a)


def omH(a):
    return a / (2.0 * (1.0 + np.sqrt(1.0 - a * a)))


NS = (4000, 16000, 64000, 256000)      # 連分数の項の数。前の段との差が CONV より小さくなるまで増やす
CONV = 1e-7


def refine(w0, al, a, lv, N, dps):
    """項の数 N での根を、近い値 w0 から割線法で求める(虚部の相対の変化が 1e-11 より小さくなるまで、最大 12 回)。"""
    mpmath.mp.dps = dps
    f = lambda w: leaver.cf_residual_mp(w, al, a, lv[1], lv[2], N)   # noqa: E731
    x0 = mpmath.mpc(w0)
    x1 = x0 + mpmath.mpc(0, 1) * (abs(x0.imag) * mpmath.mpf("1e-4") + abs(x0.real) * mpmath.mpf(10) ** (-dps + 8))
    f0, f1 = f(x0), f(x1)
    for _ in range(12):
        x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
        x0, f0, x1 = x1, f1, x2
        if abs(x1 - x0) <= mpmath.mpf("1e-11") * abs(x1.imag):
            return x1
        f1 = f(x1)
    return x1


def solve(al, a, lv, guess):
    """-> (omega, how)。how: 0 = 手がかりで解けた、1 = 水素型の初期値でやり直した、2 = 解けなかった、3 = 解けたが項の数について収束していない。
    連分数の項の数は 4000 から始め、4 倍ずつ増やして、虚部の変化が CONV より小さくなったら止める(4000 のままでは、a = 0.998 や、
    l の大きい準位の alpha <= 0.2 で足りない)。Im/Re が 1e-24 より小さいときは 80 桁で解く(40 桁では虚部が丸めに埋もれる)。"""
    for how, g in ((0, guess), (1, hyd(al, lv, a) + 0j)):
        if g is None:
            continue
        try:
            w = complex(leaver.bound_state_mp(al, a, lv[0], lv[1], lv[2], omega0=g, N=NS[0]))
            if not (np.isfinite(w.real) and np.isfinite(w.imag) and 0 < w.real < al):
                continue
            dps = 80 if abs(w.imag) < 1e-24 * w.real else 40
            wm = mpmath.mpc(leaver.bound_state_mp(al, a, lv[0], lv[1], lv[2], omega0=w if dps == 40 else w.real + 0j, N=NS[0], dps=dps)) if dps == 80 else mpmath.mpc(w)
            for N in NS[1:]:
                w2 = refine(wm, al, a, lv, N, dps)
                done = abs(w2.imag - wm.imag) <= CONV * abs(w2.imag) and abs(w2.real - wm.real) <= 1e-12 * abs(w2.real)
                wm = w2
                if done:
                    return complex(wm), how
            w = complex(wm)
            return w, 3
        except Exception:   # noqa: BLE001
            pass
    return complex("nan"), 2


def nodes_of(al, a, lv, w):
    """動径の節の数(relrates.Bound)。準位の取り違えの確かめ。数えられなければ -1。"""
    import relrates as R
    try:
        K = R.Kerr(al, a)
        xg = R.grid(K, R.r_max_for(K, R.kappa_decay(K, w.real), n_eff=lv[0]))
        return int(R.Bound(K, lv[0], lv[1], lv[2], xg, omega=w).nodes)
    except Exception:   # noqa: BLE001
        return -1


def grid_for(kind, lv):
    if kind == "check":
        P = np.load(os.path.join(SVE, "Imag_ergC_pos_%s.npz" % name(lv)))
        return P[:, 0, 0].astype(float), P[0, :, 1].astype(float)
    return np.logspace(np.log10(0.1), np.log10(min(0.61 * lv[2], 1.2)), 50), np.linspace(A_LO, A_HI, 40)


def column(job):
    """最初のスピンで、alpha の小さい側から順に。"""
    kind, lv = job
    als, sps = grid_for(kind, lv)
    out, prev = [], None
    for al in als:
        g = None if prev is None else prev[1] + hyd(al, lv, sps[0]) - hyd(prev[0], lv, sps[0])
        w, how = solve(al, sps[0], lv, g)
        out.append((w, how))
        if how != 2:
            prev = (al, w)
    return out


def row(job):
    """1 つの alpha で、スピンの小さい側から順に。育ちが止まるスピンも求める。"""
    kind, lv, i, al, w0, how0 = job
    als, sps = grid_for(kind, lv)
    ws, hows, jumps = [w0], [how0], [0.0]
    prev = (sps[0], w0) if how0 != 2 else None
    for a in sps[1:]:
        g = None if prev is None else prev[1] + hyd(al, lv, a) - hyd(al, lv, prev[0])
        w, how = solve(al, a, lv, g)
        ws.append(w)
        hows.append(how)
        jumps.append(abs(w - g) / (al ** 3 / lv[0] ** 3) if (g is not None and how != 2) else 0.0)
        if how != 2:
            prev = (a, w)
    # 育ちが止まるスピン: Re omega = m Omega_H
    good = [(a, w) for a, w in zip(sps, ws) if np.isfinite(w.real)]
    ac = None
    if good:
        def gfun(a):
            a0, w0_ = min(good, key=lambda t: abs(t[0] - a))
            w, how = solve(al, a, lv, w0_ + hyd(al, lv, a) - hyd(al, lv, a0))
            return w.real - lv[2] * omH(a)
        lo, hi = 1e-4, A_HI
        try:
            glo, ghi = gfun(lo), gfun(hi)
            if np.isfinite(glo) and np.isfinite(ghi) and glo > 0 > ghi:
                ac = brentq(gfun, lo, hi, xtol=1e-8)
        except Exception:   # noqa: BLE001
            ac = None
    jm = len(sps) // 2
    nd = nodes_of(al, sps[jm], lv, ws[jm]) if hows[jm] != 2 else -1
    return i, ws, hows, jumps, ac, nd


def part_build(nproc, kind):
    d = DIRS[kind]
    os.makedirs(d, exist_ok=True)
    lvs = LEVELS[kind]
    t0 = time.time()
    with mp.Pool(nproc) as pool:
        cols = pool.map(column, [(kind, lv) for lv in lvs])
        print("columns done %.0f s" % (time.time() - t0), flush=True)
        jobs = []
        for lv, col in zip(lvs, cols):
            als, _ = grid_for(kind, lv)
            jobs += [(kind, lv, i, float(al), col[i][0], col[i][1]) for i, al in enumerate(als)]
        res = pool.map(row, jobs, chunksize=1)
    by = {}
    for job, r in zip(jobs, res):
        by.setdefault(job[1], []).append(r)
    meta = {}
    for lv in lvs:
        als, sps = grid_for(kind, lv)
        P = np.zeros((len(als), len(sps), 3))
        N = np.zeros_like(P)
        zero, nfail, nretry, jmax, nds, nunconv = [], 0, 0, 0.0, [], 0
        for i, ws, hows, jumps, ac, nd in sorted(by[lv], key=lambda t: t[0]):
            nds.append(nd)
            for j, (w, how) in enumerate(zip(ws, hows)):
                P[i, j, :2] = N[i, j, :2] = (als[i], sps[j])
                im = w.imag if how != 2 else 0.0
                P[i, j, 2] = im if im > 0 else FLOOR
                N[i, j, 2] = -im if im < 0 else FLOOR
            nfail += sum(1 for h in hows if h == 2)
            nunconv += sum(1 for h in hows if h == 3)
            nretry += sum(1 for h in hows if h == 1)
            jmax = max(jmax, max(jumps))
            if ac is not None:
                zero.append((als[i], ac))
        nm = name(lv)
        with open(os.path.join(d, "Imag_ergC_pos_%s.npz" % nm), "wb") as f:      # 公開コードの npzwrite(配列) と同じ npy の形式
            np.save(f, P)
        with open(os.path.join(d, "Imag_ergC_neg_%s.npz" % nm), "wb") as f:
            np.save(f, N)
        with open(os.path.join(d, "Imag_zeroC_%s.dat" % nm), "w") as f:
            for al, ac in zero:
                f.write("%r\t%r\n" % (float(al), float(ac)))
        meta[nm] = dict(shape=list(P.shape[:2]), alpha=[float(als[0]), float(als[-1])], fail=nfail, not_converged=nunconv, retried=nretry, max_jump=jmax, zero_rows=len(zero),
                        nodes_expected=lv[0] - lv[1] - 1, nodes=nds, alpha_nodes_ok_upto=float(max([al for al, nd in zip(als, nds) if all(x == lv[0] - lv[1] - 1 for x in nds[:list(als).index(al) + 1])] or [0.0])))
        print(nm, meta[nm], flush=True)
    meta["wall"] = time.time() - t0
    json.dump(meta, open(os.path.join(d, "build_meta.json"), "w"), indent=1)
    print("wall %.0f s" % (time.time() - t0))


def signed(P, N):
    p, q = P[:, :, 2], N[:, :, 2]
    return np.where(p > 1e-99, p, np.where(q > 1e-99, -q, 0.0))


def part_compare():
    out = dict(check={}, new={})
    for lv in LEVELS["check"]:
        nm = name(lv)
        Sp, Sn = np.load(os.path.join(SVE, "Imag_ergC_pos_%s.npz" % nm)), np.load(os.path.join(SVE, "Imag_ergC_neg_%s.npz" % nm))
        if Sp.shape != Sn.shape:        # 844: 配られている「減る側」の表は格子が違う。育つ側だけ比べる
            Sn = np.full_like(Sp, FLOOR)
        S = signed(Sp, Sn)
        P = np.load(os.path.join(DIRS["check"], "Imag_ergC_pos_%s.npz" % nm))
        O = signed(P, np.load(os.path.join(DIRS["check"], "Imag_ergC_neg_%s.npz" % nm)))
        al, a = P[:, :, 0], P[:, :, 1]
        zs = np.loadtxt(os.path.join(SVE, "Imag_zeroC_%s.dat" % nm))
        zo = np.loadtxt(os.path.join(DIRS["check"], "Imag_zeroC_%s.dat" % nm))
        both = (S != 0) & (O != 0)
        dev = np.where(both, np.abs(S / np.where(O == 0, 1, O) - 1), np.nan)
        okrow = np.array([al_ <= json.load(open(os.path.join(DIRS["check"], "build_meta.json")))[nm]["alpha_nodes_ok_upto"] for al_ in P[:, 0, 0]])[:, None] & np.ones_like(both)
        res = {}
        for tag, sel in (("all", np.ones_like(both)), ("alpha_0.1_to_0.6", (al >= 0.1) & (al <= 0.6)), ("alpha_0.2_up_nodes_ok", (al >= 0.2) & okrow), ("alpha_above_0.6", al > 0.6), ("alpha_below_0.1", al < 0.1)):
            s = sel & both
            dv = dev[s]
            res[tag] = dict(points=int(sel.sum()), compared=int(s.sum()), shipped_empty=int((sel & (S == 0)).sum()), ours_empty=int((sel & (O == 0)).sum()),
                            sign_differs=int((s & (S * O < 0)).sum()), within_1e6=int((dv < 1e-6).sum()), within_1e4=int((dv < 1e-4).sum()),
                            within_1e2=int((dv < 1e-2).sum()), median=float(np.median(dv)) if len(dv) else None, max=float(dv.max()) if len(dv) else None)
        # 外れた点: 育ちが止まる線からのスピンの距離
        ac_of = lambda x: np.interp(x, zo[:, 0], zo[:, 1], left=np.nan, right=np.nan)   # noqa: E731
        s = both & (al >= 0.1) & (al <= 0.6) & (dev >= 1e-4)
        dist = np.abs(a[s] - ac_of(al[s]))
        da = float(a[0, 1] - a[0, 0])
        res["outliers_0.1_0.6"] = dict(n=int(s.sum()), within_one_spin_step_of_threshold=int((dist <= da).sum()), at_top_spin=int((a[s] > 0.99).sum()),
                                       other=int(((dist > da) & (a[s] <= 0.99)).sum()), other_points=[[float(x), float(y), float(z)] for x, y, z in zip(al[s][(dist > da) & (a[s] <= 0.99)], a[s][(dist > da) & (a[s] <= 0.99)], (S / np.where(O == 0, 1, O))[s][(dist > da) & (a[s] <= 0.99)])][:12])
        # 育ちが止まるスピンの表
        zi = np.interp(zs[:, 0], zo[:, 0], zo[:, 1], left=np.nan, right=np.nan)
        dz = np.abs(zs[:, 1] - zi)
        ok = np.isfinite(dz)
        res["zero"] = dict(shipped_rows=len(zs), our_rows=len(zo), compared=int(ok.sum()), median_abs=float(np.median(dz[ok])), max_abs=float(dz[ok].max()),
                           within_1e3=int((dz[ok] < 1e-3).sum()))
        res["build"] = json.load(open(os.path.join(DIRS["check"], "build_meta.json")))[nm]
        out["check"][nm] = res
        r = res["alpha_0.1_to_0.6"]
        print(nm, "0.1-0.6: cmp %d  <1e-6 %d  <1e-4 %d  sign %d  max %.1e | outliers: near thr %d top spin %d other %d | zero med %.1e max %.1e | fail %d retry %d" % (
            r["compared"], r["within_1e6"], r["within_1e4"], r["sign_differs"], r["max"] or 0, res["outliers_0.1_0.6"]["within_one_spin_step_of_threshold"],
            res["outliers_0.1_0.6"]["at_top_spin"], res["outliers_0.1_0.6"]["other"], res["zero"]["median_abs"], res["zero"]["max_abs"], res["build"]["fail"], res["build"]["retried"]))
    mf = os.path.join(DIRS["new"], "build_meta.json")
    if os.path.exists(mf):
        meta = json.load(open(mf))
        for lv in LEVELS["new"]:
            nm = name(lv)
            P = np.load(os.path.join(DIRS["new"], "Imag_ergC_pos_%s.npz" % nm))
            O = signed(P, np.load(os.path.join(DIRS["new"], "Imag_ergC_neg_%s.npz" % nm)))
            al, a = P[:, :, 0], P[:, :, 1]
            z = np.loadtxt(os.path.join(DIRS["new"], "Imag_zeroC_%s.dat" % nm))
            ac = np.interp(al, z[:, 0], z[:, 1], left=np.nan, right=np.nan)
            wrong = np.isfinite(ac) & (((a > ac) & (O < 0)) | ((a < ac) & (O > 0)))        # 育ちが止まる線と符号が合わない点
            out["new"][nm] = dict(build=meta[nm], empty=int((O == 0).sum()), positive=int((O > 0).sum()), negative=int((O < 0).sum()), sign_vs_threshold_mismatch=int(wrong.sum()),
                                  zero_monotone=bool(np.all(np.diff(z[:, 1]) > 0)), zero_alpha=[float(z[0, 0]), float(z[-1, 0])])
            print(nm, out["new"][nm])
    json.dump(out, open(os.path.join(OUT, "e49_tables.json"), "w"), indent=1)


def part_bands():
    """n = 8 の準位ごとに、alpha の行を「配布分と合う / 合わない」に分ける(alpha >= 0.1、いちばん上のスピンの列は別に数える)。"""
    out = {}
    meta = json.load(open(os.path.join(DIRS["check"], "build_meta.json")))
    for lv in LEVELS["check"]:
        nm = name(lv)
        Sp, Sn = np.load(os.path.join(SVE, "Imag_ergC_pos_%s.npz" % nm)), np.load(os.path.join(SVE, "Imag_ergC_neg_%s.npz" % nm))
        pos_only = Sp.shape != Sn.shape
        if pos_only:
            Sn = np.full_like(Sp, FLOOR)
        S = signed(Sp, Sn)
        P = np.load(os.path.join(DIRS["check"], "Imag_ergC_pos_%s.npz" % nm))
        O = signed(P, np.load(os.path.join(DIRS["check"], "Imag_ergC_neg_%s.npz" % nm)))
        al = P[:, 0, 0]
        nds = meta[nm]["nodes"]
        rows = []
        for i in range(len(al)):
            if al[i] < 0.1:
                continue
            both = (S[i, :-1] != 0) & (O[i, :-1] != 0)
            r = S[i, :-1][both] / O[i, :-1][both]
            dv = np.abs(r - 1)
            rows.append(dict(alpha=float(al[i]), nodes_ok=bool(nds[i] == meta[nm]["nodes_expected"]), compared=int(both.sum()), shipped_empty=int((S[i, :-1] == 0).sum()),
                             agree_1e4=int((dv < 1e-4).sum()), agree_1e2=int((dv < 1e-2).sum()), sign_differs=int((r < 0).sum()),
                             median_ratio_of_disagree=float(np.median(r[dv >= 1e-2])) if (dv >= 1e-2).any() else None,
                             top_spin_ratio=float(S[i, -1] / O[i, -1]) if S[i, -1] != 0 and O[i, -1] != 0 else None))
        good = [x for x in rows if x["compared"] > 0 and x["agree_1e4"] >= 0.9 * x["compared"] and x["shipped_empty"] == 0]
        bad = [x for x in rows if not (x["compared"] > 0 and x["agree_1e2"] >= 0.9 * x["compared"])]
        hi = [x for x in bad if good and x["alpha"] > good[-1]["alpha"]]
        lo = [x for x in bad if good and x["alpha"] < good[0]["alpha"]]
        tops = [abs(x["top_spin_ratio"] - 1) for x in good if x["top_spin_ratio"] is not None]
        out[nm] = dict(pos_only=pos_only, rows=rows, n_rows=len(rows), good_rows=len(good), good_alpha=[good[0]["alpha"], good[-1]["alpha"]] if good else None,
                       bad_rows_above=len(hi), bad_above_from=hi[0]["alpha"] if hi else None, bad_above_nodes_ok=sum(1 for x in hi if x["nodes_ok"]),
                       bad_above_ratios=[round(x["median_ratio_of_disagree"], 3) for x in hi if x["median_ratio_of_disagree"] is not None][:12],
                       bad_rows_below=len(lo), bad_below_upto=lo[-1]["alpha"] if lo else None, top_spin_max_dev_in_good=max(tops) if tops else None,
                       points_good_rows=int(sum(x["compared"] for x in good)), agree_1e4_good_rows=int(sum(x["agree_1e4"] for x in good)),
                       not_converged=meta[nm]["not_converged"], fail=meta[nm]["fail"])
        o = out[nm]
        print(nm, "rows(alpha>=0.1) %d good %d" % (o["n_rows"], o["good_rows"]), "good alpha", o["good_alpha"] and ["%.3f" % v for v in o["good_alpha"]],
              "| above: %d rows from %s (nodes ok %d) ratios %s" % (o["bad_rows_above"], o["bad_above_from"] and "%.3f" % o["bad_above_from"], o["bad_above_nodes_ok"], o["bad_above_ratios"]),
              "| below: %d upto %s" % (o["bad_rows_below"], o["bad_below_upto"] and "%.3f" % o["bad_below_upto"]), "| top spin max dev %s" % o["top_spin_max_dev_in_good"],
              "| agree %d/%d" % (o["agree_1e4_good_rows"], o["points_good_rows"]))
    # 照合の 60 点の alpha の範囲(E45 の出力から)と、新しい表の範囲
    def find(o):
        if isinstance(o, dict):
            return [o] if ("alpha" in o and "pid" in o) else [x for v in o.values() for x in find(v)]
        return [x for v in o for x in find(v)] if isinstance(o, list) else []
    al60 = {r["pid"]: r["alpha"] for r in find(json.load(open(os.path.join(OUT, "e45.json"))))}
    mnew = json.load(open(os.path.join(DIRS["new"], "build_meta.json")))
    out["points60"] = dict(n=len(al60), alpha_min=min(al60.values()), alpha_max=max(al60.values()), below_0p1=sum(1 for v in al60.values() if v < 0.1),
                           between_0p1_0p2=sum(1 for v in al60.values() if 0.1 <= v < 0.2), new_tables_nodes_ok_upto={k: v["alpha_nodes_ok_upto"] for k, v in mnew.items() if k != "wall"},
                           new_tables_wall_h=mnew["wall"] / 3600, check_tables_wall_h=meta["wall"] / 3600)
    print(out["points60"])
    json.dump(out, open(os.path.join(OUT, "e49_bands.json"), "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "bands":
        part_bands()
    elif sys.argv[1] == "build":
        part_build(int(sys.argv[2]), sys.argv[3])
    else:
        part_compare()
