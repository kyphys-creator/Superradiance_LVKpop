"""E42: 公開コード(Witte & Mummery の Axion_SR)の「超放射の率が 0 になるスピン」の表の外れた値と、それが解に出す効果(2026-11-30)。

公開コードは、準位ごとに、超放射の率が 0 になるスピン a_c(alpha) の表(rate_sve/Imag_zeroC_<nlm>.dat)を持ち、率がこのスピンで 0 になるように
内挿する。E39 の見積もりを Teukolsky の率でやり直したとき(背景は E41 の解)、722 と 822 が、見積もりでは育たないのに解では育つ点があった。
調べると、722 の表の alpha = 0.3065 の行と、822 の表の alpha = 0.3475 の行が、まわりの行から外れて低く、322 のしきいより下にある。
同じ l = m の列では、n が大きいほど振動数が高いので、しきいのスピンも高いはずである。この外れのために、公開コードの解では、322 が BH のスピンを
自分のしきいまで下げたあとも、722(または 822)が超放射で育つ。

  scan     84 準位の表で、まわりの alpha から外れた行を探す(「このノートの式」は m Omega_H = omega になるスピン。振動数は sr.omega_over_mu)
  mkfix    公開コードの写し Refs/code/wm_zerofix を作る(コードは同じ。表は元の場所を指し、l = m の準位の表で、外れていて、かつ列の底
           (n = l + 1)のしきいより下にある行だけを直した表に替える)
  run [並列] [秒] [pid,...]   E35 の 60 点を、直した写しで解く(設定は E41 の N8kerr と同じ。結果は wm_runs_pts/pid<番号>/N8kerr_zfix)
  eval     直す前(N8kerr)と比べる
  est      E39 の見積もりのやり直し(Teukolsky の率、N8kerr の背景)から、l = m = 3 の列の余裕と、722・822 の確かめの外れを集める
  trace    直す前の解で 722 が育つ様子(pid 19010750)
出力 out/e42.json。公開コードの表の値はリポジトリに写さない(外れた行の「このノートの式との差」だけを書く)。写しも実行の結果も git に入れない。
"""
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out")
import sr  # noqa: E402
import e33_nmax8 as E33  # noqa: E402
import e35_wm_points as E35  # noqa: E402
import e36_wm_table as E36  # noqa: E402
import e41_kerr_resolve as E41  # noqa: E402

CODE = os.path.abspath(os.path.join(HERE, "..", "..", "Refs", "code"))
SRC0 = os.path.join(CODE, "Axion_SR", "src")
FIXSRC = os.path.join(CODE, "wm_zerofix", "src")
KIND0, KIND = "N8kerr", "N8kerr_zfix"
A_MAX = 0.6            # 調べる alpha の上限(この研究で使うのは 0.5 あたりまで)
OUTLIER = 3e-4         # 外れの判定: 前後 4 行ずつの中央値からのずれ
TOL, DT_REL = 0.03, 0.02
AGES = [1e6, 1e7, 1e8, 1e9, 1e10]
GROWN = 1e-3           # 「育った」: 占有が、その時刻のいちばん大きい準位のこの倍以上


def save_part(key, val):
    path = os.path.join(OUT, "e42.json")
    d = json.load(open(path)) if os.path.exists(path) else {}
    d[key] = val
    json.dump(d, open(path, "w"), indent=1, default=float)


def chi_crit(alpha, n, l, m):
    """m Omega_H = omega(このノートの振動数の式)になるスピン。二分法。"""
    lo, hi = 0.0, 0.99999
    for _ in range(60):
        c = 0.5 * (lo + hi)
        if m * c / (2 * (1 + np.sqrt(1 - c * c))) / alpha - float(sr.omega_over_mu(alpha, n, l, m, c)) > 0:
            hi = c
        else:
            lo = c
    return 0.5 * (lo + hi)


def zero_tables(src=SRC0):
    out = {}
    for f in sorted(glob.glob(os.path.join(src, "rate_sve", "Imag_zeroC_*.dat"))):
        s = re.search(r"zeroC_(\d)(\d)(\d)\.dat$", f)
        if s:
            out[tuple(int(x) for x in s.groups())] = f
    return out


def offsets(k, path):
    """表の行(alpha <= A_MAX、0 < a_c < 0.998)ごとの、(表の値 - このノートの式)と、前後 4 行ずつの中央値。"""
    z = np.loadtxt(path)
    rows = np.flatnonzero((z[:, 0] <= A_MAX) & (z[:, 1] < 0.998) & (z[:, 1] > 0.0))
    d = z[rows, 1] - np.array([chi_crit(a, *k) for a in z[rows, 0]])
    med = np.array([np.median(np.concatenate([d[max(i - 4, 0):i], d[i + 1:i + 5]])) if len(d) > 1 else 0.0 for i in range(len(d))])
    return z, rows, d, med


def part_scan():
    T = zero_tables()
    res, below = [], []
    for k, path in T.items():
        z, rows, d, med = offsets(k, path)
        if len(rows) < 9:
            continue
        base = T.get((k[1] + 1, k[1], k[2])) if k[1] == k[2] and k[0] > k[1] + 1 else None      # 同じ列の底(n = l + 1)
        zb = np.loadtxt(base) if base else None
        for i, r in enumerate(rows):
            lowb = bool(zb is not None and z[r, 1] < np.interp(z[r, 0], zb[:, 0], zb[:, 1]))
            if abs(d[i] - med[i]) > OUTLIER:
                rec = dict(level="%d%d%d" % k, row=int(r), alpha=float(z[r, 0]), offset=float(d[i] - med[i]), below_ladder_base=lowb,
                           minus_base=float(z[r, 1] - np.interp(z[r, 0], zb[:, 0], zb[:, 1])) if zb is not None else None)
                res.append(rec)
                if lowb and abs(d[i] - med[i]) > OUTLIER:           # 直す行: 外れていて、かつ列の底のしきいより下
                    below.append(rec)
    lev = sorted({r["level"] for r in res})
    typ = float(np.median(np.abs(np.concatenate([offsets(k, p)[2] for k, p in T.items() if k[1] == k[2]]))))
    out = dict(tables=len(T), alpha_max=A_MAX, outlier=OUTLIER, levels_with_outliers=len(lev), outlier_rows=len(res), typical_abs_offset_lm=typ,
               below_ladder_base=below, rows=res)
    save_part("scan", out)
    print("tables", len(T), "| levels with outliers", len(lev), "| rows", len(res), "| typical |offset| (l = m)", "%.1e" % typ)
    for r in res:
        print("  %s alpha %.4f offset %+.5f %s" % (r["level"], r["alpha"], r["offset"], "<-- below the ladder base by %.5f" % -r["minus_base"] if r["below_ladder_base"] else ""))


def part_mkfix():
    scan = json.load(open(os.path.join(OUT, "e42.json")))["scan"]
    fix = {}
    for r in scan["below_ladder_base"]:
        fix.setdefault(r["level"], []).append(r["row"])
    assert fix, "no rows to fix"
    if not os.path.isdir(FIXSRC):
        shutil.copytree(SRC0, FIXSRC, symlinks=True, ignore=shutil.ignore_patterns("rate_sve"))
        os.makedirs(os.path.join(FIXSRC, "rate_sve"))
        for nm in os.listdir(os.path.join(SRC0, "rate_sve")):
            os.symlink(os.path.join(SRC0, "rate_sve", nm), os.path.join(FIXSRC, "rate_sve", nm))
    done = []
    for lev, rows in fix.items():
        k = tuple(int(c) for c in lev)
        src = os.path.join(SRC0, "rate_sve", "Imag_zeroC_%s.dat" % lev)
        dst = os.path.join(FIXSRC, "rate_sve", "Imag_zeroC_%s.dat" % lev)
        z = np.loadtxt(src)
        lines = open(src).read().split("\n")
        for r in rows:                                             # 直す値: このノートの式 + 両隣の行の(表 - 式)の平均
            nb = [z[j, 1] - chi_crit(z[j, 0], *k) for j in (r - 1, r + 1) if 0 <= j < len(z) and j not in rows]
            new = chi_crit(z[r, 0], *k) + float(np.mean(nb))
            a_txt = lines[r].split("\t")[0]
            assert abs(float(a_txt) - z[r, 0]) < 1e-12
            lines[r] = a_txt + "\t" + repr(float(new))
            done.append(dict(level=lev, alpha=float(z[r, 0]), shift=float(new - z[r, 1])))
        if os.path.islink(dst) or os.path.exists(dst):
            os.remove(dst)
        open(dst, "w").write("\n".join(lines))
    # 確かめ: 替えた表のほかは、元と同じ中身を指している。コードも同じ
    same_code = all(open(os.path.join(SRC0, f), "rb").read() == open(os.path.join(FIXSRC, f), "rb").read()
                    for f in ("solve_system_unified.jl", "load_rates.jl", os.path.join("Numerics", "rate_interpolation.jl"), os.path.join("Nlevels_Runs", "run_Nlevels.jl")))
    real = [nm for nm in os.listdir(os.path.join(FIXSRC, "rate_sve")) if not os.path.islink(os.path.join(FIXSRC, "rate_sve", nm))]
    out = dict(fixed=done, same_code=bool(same_code), replaced_files=sorted(real), entries=len(os.listdir(os.path.join(FIXSRC, "rate_sve"))))
    save_part("mkfix", out)
    print(json.dumps(out, indent=1))


def part_run(nproc=6, wall=1500, only=None):
    assert os.path.isdir(FIXSRC), "run mkfix first"
    import e30_wm_code as W
    pts = [p for p in E35.points() if only is None or p["pid"] in only]
    jobs = []
    for pt in pts:
        d = E35.run_dir(pt, KIND)
        _, args = E41.job(pt)
        args[args.index("--outdir") + 1] = os.path.abspath(d)
        jobs.append((d, args))
    rng = np.random.default_rng(3)
    jobs = [jobs[i] for i in rng.permutation(len(jobs))]
    env = dict(os.environ, NL_MAX_WALL_SEC=str(wall), WM_SRC_DIR=FIXSRC, NL_GW_KERR_DIR=E41.KDIR, OPENBLAS_NUM_THREADS="1", JULIA_NUM_THREADS="1")
    os.makedirs(E36.RUNS, exist_ok=True)
    print(len(jobs), "points,", nproc, "julia sessions, wall", wall, "s, source", FIXSRC, flush=True)
    t0, procs = time.time(), []
    for i in range(nproc):
        part = jobs[i::nproc]
        if not part:
            continue
        jf = os.path.join(E36.RUNS, "jobs_e42_%s_%d.tsv" % (KIND, i))
        open(jf, "w").write("".join("\t".join(a) + "\n" for _, a in part))
        lf = open(os.path.join(E36.RUNS, "jobs_e42_%s_%d.log" % (KIND, i)), "w")
        procs.append(subprocess.Popen(["julia", "--project=" + W.ENV, os.path.join(HERE, "e36_wm_batch.jl"), jf], stdout=lf, stderr=subprocess.STDOUT, env=env))
    for p in procs:
        p.wait()
    print("wall %.0f s" % (time.time() - t0), flush=True)


def _levels(d):
    """実行の結果から、1e3 yr より後に育った準位(占有が、その時刻のいちばん大きい準位の GROWN 倍以上で、かつ全体の最大の 1e-6 倍以上)。"""
    import e39_level_growth as G
    rr = G.read_run(d)
    if rr is None:
        return None
    t, u = rr["t"], rr["u"]
    m = t >= 1e3
    dom = u[:, m].max(axis=0)
    big = 1e-6 * u.max()                                           # まだ何も育っていない時期(どの準位も種のまま)を数えないため
    seed = 1e20 * float(u[:, 0].min())                             # 種のまま(何も育たない点)を数えない
    grown = {G.label(k): float(u[i, m].max()) for i, k in enumerate(rr["modes"]) if ((u[i, m] >= GROWN * dom) & (u[i, m] >= big) & (u[i, m] >= seed)).any()}
    return dict(grown=grown, u722=float(u[rr["modes"].index((7, 2, 2)), m].max()), u822=float(u[rr["modes"].index((8, 2, 2)), m].max()), u_max=float(u[:, m].max()))


def part_eval():
    import kinn
    import e25_refs8 as E25
    TG = E25.TG
    inT = (TG >= 1e5) & (TG <= E35.T_END)
    direct = E35._direct()
    rows = []
    for pt in E35.points():
        row = dict(pid=pt["pid"], group=pt["group"], piece=pt["piece"], alpha=pt["alpha"], log10_f=float(np.log10(pt["f"])),
                   in_region=bool(pt["alpha"] >= E35.R.REGION_A_MIN and pt["f"] >= 10.0 ** E35.R.REGION_LF_MIN))
        sol = {}
        for nm in (KIND0, KIND):
            d = E35.run_dir(pt, nm)
            w = E33.read_wm(d)
            if w is None:
                continue
            sol[nm] = (E33.at(w, TG), float(w["t"][-1]), w)
            row[nm] = dict(T_end=float(w["t"][-1]), secs=E36.read_done(d)[1], chi=[float(np.interp(np.log(a), np.log(w["t"]), w["chi"])) if a <= w["t"][-1] else None for a in AGES],
                           chi_end=float(w["chi"][-1]), **_levels(d))
        if pt["pid"] in direct:
            cd, nv = direct[pt["pid"]]
            if nv >= 2:
                sol["direct"] = (np.concatenate([cd[:nv], np.full(len(TG) - nv, cd[nv - 1])]), float(TG[nv - 1]), dict(t=TG[:nv], chi=cd[:nv]))
        for a, b in ((KIND0, KIND), ("direct", KIND), ("direct", KIND0)):
            if a in sol and b in sol:
                end = min(sol[a][1], sol[b][1])
                n = int(np.searchsorted(TG, end * 1.0000001, side="right"))
                if n < 2:
                    continue
                dd = kinn._tol_dist(TG[:n], sol[a][0][:n], sol[b][0][:n], DT_REL)
                m = inT[:n]
                if not m.any():
                    continue
                k = int(np.flatnonzero(m)[np.argmax(dd[m])])
                q = dict(max_tol=float(dd[m].max()), T_at_max=float(TG[k]), chi_a=float(sol[a][0][k]), chi_b=float(sol[b][0][k]))
                if q["max_tol"] > TOL:
                    mid = 0.5 * (q["chi_a"] + q["chi_b"])
                    q["mid"] = mid
                    for nm in sorted({a, b}):
                        w = sol[nm][2]
                        mm = w["t"] >= E35.T_SAVE0
                        q["cross_" + nm] = E33.cross(w["t"][mm], w["chi"][mm], mid)
                row[f"{a}_vs_{b}"] = q
        rows.append(row)
        q = row.get(f"{KIND0}_vs_{KIND}")
        g0, g1 = row.get(KIND0, {}).get("grown", {}), row.get(KIND, {}).get("grown", {})
        print("%-13s pid %-9d p%2d a %.3f lf %5.2f | before vs fixed %s | grown before: %s | fixed: %s" % (
            row["group"], row["pid"], row["piece"], row["alpha"], row["log10_f"], "-" if q is None else "%.3f" % q["max_tol"], " ".join(sorted(g0)), " ".join(sorted(g1))), flush=True)

    def summ(sel, key):
        v = [r for r in rows if sel(r) and key in r]
        y = np.array([r[key]["max_tol"] for r in v])
        return dict(n=len(v), within_0p01=int((y <= 0.01).sum()), within_0p03=int((y <= TOL).sum()), above_0p03=int((y > TOL).sum()), max=float(y.max()) if len(y) else None)
    both = [r for r in rows if KIND0 in r and KIND in r]
    hi = lambda r, nm: [x for x in ("722", "822") if x in r[nm]["grown"]]                                # noqa: E731
    out = dict(points=len(rows), solved=len([r for r in rows if KIND in r]), reached_end=int(sum(r[KIND]["T_end"] >= E35.T_END * 0.999 for r in rows if KIND in r)),
               grown_722_822_before=[dict(pid=r["pid"], levels=hi(r, KIND0)) for r in both if hi(r, KIND0)],
               grown_722_822_fixed=[dict(pid=r["pid"], levels=hi(r, KIND)) for r in both if hi(r, KIND)],
               before_vs_fixed=dict(in_region=summ(lambda r: r["in_region"], f"{KIND0}_vs_{KIND}"), outside_region=summ(lambda r: not r["in_region"], f"{KIND0}_vs_{KIND}")),
               direct_vs_fixed=dict(in_region=summ(lambda r: r["in_region"], f"direct_vs_{KIND}"), outside_region=summ(lambda r: not r["in_region"], f"direct_vs_{KIND}")),
               direct_vs_before=dict(in_region=summ(lambda r: r["in_region"], f"direct_vs_{KIND0}"), outside_region=summ(lambda r: not r["in_region"], f"direct_vs_{KIND0}")), rows=rows)
    save_part("eval", out)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


def part_est():
    """E39 の見積もりのやり直し(Teukolsky の率、N8kerr の背景。out/work/e39_N8kerr)から、l = m = 3 の列の余裕と、722・822 の確かめの外れを集める。"""
    rows = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(OUT, "work", "e39_N8kerr", "pid*.json")))]
    summ = json.load(open(os.path.join(OUT, "e39_N8kerr.json")))
    m3, bad, lm = [], [], {}
    for r in rows:
        ex = [e for e in r["excluded"] if e["l"] == 3 and e["m"] == 3]
        if ex:
            e = min(ex, key=lambda e: e["margin"])
            m3.append(dict(pid=r["pid"], piece=r["piece"], alpha=r["alpha"], log10_f=r["log10_f"], level=e["level"], L_max=e["L_max"], margin=e["margin"]))
        for v in r["validation"]:
            if v["level"] in ("722", "822") and v["L_actual_max_linear"] >= 100 and v["L_pred_there"] < 1.0:
                bad.append(dict(pid=r["pid"], piece=r["piece"], alpha=r["alpha"], level=v["level"], L_actual=v["L_actual_max_linear"], L_pred=v["L_pred_there"]))
        exd = {e["level"]: e for e in r["excluded"]}
        for key in {(exd[g]["l"], exd[g]["m"]) for g in r["grows"] if g in exd}:
            lm["%d%d" % key] = lm.get("%d%d" % key, 0) + 1
    mg = np.array([x["margin"] for x in m3])
    pk = summ["validation"]["peak"]
    out = dict(points=len(rows), in_region_points=32, m3_points=len(m3), m3_grow=int((mg <= 0).sum()), m3_within_60=sorted([x for x in m3 if x["margin"] <= 60], key=lambda x: x["margin"]),
               m3_min_other=float(np.sort(mg)[len([x for x in m3 if x["margin"] <= 60])]), mismatch_722_822=bad, grows_by_lm=lm,
               sr_driven={k: pk["sr_driven"][k] for k in ("n", "within_0p5", "within_2", "within_10", "median", "max")},
               si_fed={k: pk["si_fed"][k] for k in ("n", "within_2", "within_10", "median", "max")})
    # 722・822 の外れを除いた、超放射で育つ準位の確かめ
    val = [(abs(v["L_pred_there"] - v["L_actual_max_linear"]), v["level"], r["pid"]) for r in rows for v in r["validation"] if v["L_actual_max_linear"] >= 20 and v["sr"] > v["gain"]]
    rest = np.array([x[0] for x in val if not (x[1] in ("722", "822") and any(b["pid"] == x[2] and b["level"] == x[1] for b in bad))])
    out["sr_driven_without_722_822"] = dict(n=int(len(rest)), within_0p5=int((rest <= 0.5).sum()), within_2=int((rest <= 2).sum()), within_10=int((rest <= 10).sum()), max=float(rest.max()))
    save_part("est", out)
    print(json.dumps(out, indent=1))


def part_trace(pid=19010750, k=(7, 2, 2)):
    """直す前の解(N8kerr)で、準位 k が育つ様子: 伸び始め、いちばん大きい準位に並ぶ年齢、そのあとのスピン。直した解での k の最大も書く。"""
    import e39_level_growth as G
    pt = [p for p in E35.points() if p["pid"] == pid][0]
    res = dict(pid=pid, level=G.label(k), alpha0=pt["alpha"])
    for nm in (KIND0, KIND):
        rr = G.read_run(E35.run_dir(pt, nm))
        t, u, chi, M = rr["t"], rr["u"], rr["chi"], rr["M"]
        i = rr["modes"].index(k)
        uq = float(u[:, 0].min())
        L = np.log(np.maximum(u[i], uq) / uq)
        late = t >= 1e5
        rec = dict(L_max_after_1e5yr=float(L[late].max()))
        if nm == KIND0:
            j0 = int(np.flatnonzero(late & (L > 1.0))[0])
            j1 = int(np.flatnonzero(late & (u[i] >= u.max(axis=0) * 0.999))[0])
            a_now = pt["alpha"] * M[j0] / M[0]
            rec.update(t_start=float(t[j0]), t_dominant=float(t[j1]), chi_then=float(chi[j0]), alpha_then=float(a_now), chi_crit_this_note=chi_crit(a_now, *k),
                       chi_crit_322_this_note=chi_crit(a_now, 3, 2, 2), efolds=float(L[j1] - L[j0]), chi_end=float(chi[-1]),
                       dominant_before=G.label(rr["modes"][int(np.argmax(u[:, j0]))]))
        res[nm] = rec
    save_part("trace", res)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    if part == "scan":
        part_scan()
    elif part == "mkfix":
        part_mkfix()
    elif part == "run":
        only = {int(x) for x in sys.argv[4].split(",")} if len(sys.argv) > 4 else None
        part_run(int(sys.argv[2]) if len(sys.argv) > 2 else 6, int(sys.argv[3]) if len(sys.argv) > 3 else 1500, only)
    elif part == "est":
        part_est()
    elif part == "trace":
        part_trace()
    elif part == "eval":
        part_eval()
    else:
        raise SystemExit(__doc__)
