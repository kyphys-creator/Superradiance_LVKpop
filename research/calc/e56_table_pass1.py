"""E56: 表の作り直しの 1 回目(Hoffman2、表の全部 321,300 節、D23 の設定、1 節の上限 300 秒)の結果を数える。

Hoffman2 で wmtab.py(h2/wm_submit.sh wmprod 480 12:00:00 40G 8、WMTAB_WALL=300)が作った build8_*.npz と log/ を持ち帰ったフォルダを読む。
  count <フォルダ> : 節の数、最後まで解けた節・上限に当たった節・エラー、区分・alpha・f ごとの割合、届いた mu T、本ごとの時間・CPU・メモリ
  wall <フォルダ> <見本のフォルダ> : 上限に当たった節を、いまの表(D18、out/reftab8.npz)と節ごとに照らす。E55 の見本(Hoffman2、上限 900 秒)の
                     170 節で、上限 300 秒と 900 秒の結果を比べる(出力は e56.json の wall)
  pick <フォルダ> <出力のフォルダ> [数] [f の下] [f の上] : 上限に当たった節のうち log10 f が [下, 上) の節(既定は 16 以上)から無作為に選んで(既定 40 節、種 56)、出力のフォルダに
                     build8_nodes.npy を置く(wmtab.py task 1 1 <出力のフォルダ> がそのまま読む。長い上限で解けるかの確かめ用)
  long <フォルダ> <長い上限の結果のフォルダ> : 長い上限で解いた節を、1 回目と比べる(出力は e56.json の long)
  stuck <出力のフォルダ> <秒> <節>... : 進まない節(p,ia,js,kf,il をコンマでつないで渡す)を、公開コードの歩みの記録(NL_DIAG=1)つきで解く。
                     出力は消さない(Mac Studio で。節ごとに julia を 1 本)。どの準位が歩みを縛るかを見るため
  diff <フォルダ>  : 1 回目といまの表(D18)の両方で最後まで解けた節で、表の値(戻り RZ、準位 LT)の差を数える(出力は e56.json の diff)
実行: research/calc から。出力: out/e56.json。公開コードの表・一覧の中身はリポジトリに写さない。
"""
import glob
import json
import os
import re
import sys
from datetime import datetime

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out")
import reftab8 as R  # noqa: E402

CPUS = 8


def read_nodes(d):
    K, S, T, C = [], [], [], []
    caps = set()
    for f in sorted(glob.glob(os.path.join(d, "build8_*.npz"))):
        z = np.load(f, allow_pickle=True)
        K.append(z["key"]), S.append(z["status"]), T.append(z["tau_valid"]), C.append(z["secs"])
        caps.add(int(z["cap"]))
    return np.concatenate(K), np.concatenate(S), np.concatenate(T), np.concatenate(C), sorted(caps), len(K)


def read_logs(d):
    rows = []
    for f in sorted(glob.glob(os.path.join(d, "log", "*.out"))):
        s = open(f, errors="replace").read()
        m0 = re.search(r"=== buildwm (\d+)/\d+ job (\S+) on (\S+) \((.*)\) julia.* start (\S+ \S+)", s)
        m1 = re.search(r"=== end (\S+ \S+) exit (\d+)", s)
        mt = re.findall(r"task \d+: saved (\d+)/(\d+) nodes, (\d+) not solved, (\d+) s", s)
        mm = re.search(r"peak memory \(cgroup\): (\d+)", s)
        if not (m0 and m1):
            rows.append(dict(file=os.path.basename(f), ok=False))
            continue
        fmt = "%Y-%m-%d %H:%M:%S"
        el = (datetime.strptime(m1.group(1), fmt) - datetime.strptime(m0.group(5), fmt)).total_seconds()
        rows.append(dict(file=os.path.basename(f), ok=True, task=int(m0.group(1)), job=m0.group(2), cpu=re.sub(r"\s+", " ", m0.group(4)), exit=int(m1.group(2)), elapsed=el,
                         saved=int(mt[-1][0]) if mt else None, nodes=int(mt[-1][1]) if mt else None, mem=int(mm.group(1)) if mm else None))
    return rows


def frac_by(vals, w, edges=None):
    out = []
    if edges is None:
        for v in np.unique(vals):
            m = vals == v
            out.append(dict(value=float(v), nodes=int(m.sum()), wall=int(w[m].sum()), frac=float(w[m].mean())))
    else:
        for a, b in zip(edges[:-1], edges[1:]):
            m = (vals >= a) & (vals < b)
            if m.any():
                out.append(dict(lo=float(a), hi=float(b), nodes=int(m.sum()), wall=int(w[m].sum()), frac=float(w[m].mean())))
    return out


def part_count(d):
    k, s, t, c, caps, nfile = read_nodes(d)
    w = s == 1
    full = s == 0
    alpha, lf = R.A_NODES[k[:, 1]], R.LF_NODES[k[:, 3]]
    tw = t[w]
    logs = read_logs(d)
    good = [x for x in logs if x["ok"]]
    cpus = {}
    for x in good:
        cpus.setdefault(x["cpu"], []).append(x["elapsed"])
    res = dict(folder=os.path.basename(os.path.normpath(d)), files=nfile, cap_s=caps, nodes=int(len(s)), unique_nodes=int(len(np.unique(k, axis=0))), table_nodes=int(len(R.all_nodes())),
               n_full=int(full.sum()), n_wall=int(w.sum()), n_error=int((s == 2).sum()), frac_wall=float(w.mean()),
               solve_core_h=float(c.sum() / 3600), solve_core_h_wall=float(c[w].sum() / 3600), median_secs_full=float(np.median(c[full])), p90_secs_full=float(np.quantile(c[full], 0.9)),
               tau_max=float(R.TAU_GRID[-1]), wall_tau_quantiles={q: float(np.quantile(tw, float(q))) for q in ("0.1", "0.25", "0.5", "0.75", "0.9")},
               wall_tau_lt_0p001=int((tw < 1e-3).sum()), wall_tau_ge_half=int((tw >= 0.5 * R.TAU_GRID[-1]).sum()), wall_tau_ge_0p1=int((tw >= 0.1).sum()),
               by_piece=frac_by(k[:, 0], w), by_alpha=frac_by(alpha, w, [0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.51]), by_log10f=frac_by(lf, w, [8, 10, 12, 14, 16, 18, 20.6]), by_M=frac_by(k[:, 4], w),
               alpha_range=[float(R.A_NODES[0]), float(R.A_NODES[-1])], log10f_range=[float(R.LF_NODES[0]), float(R.LF_NODES[-1])],
               logs=len(logs), logs_bad=[x["file"] for x in logs if not x["ok"]], exit_nonzero=int(sum(x["exit"] != 0 for x in good)), tasks=len({x["task"] for x in good}),
               alloc_core_h=float(sum(x["elapsed"] for x in good) * CPUS / 3600), elapsed_h=[float(min(x["elapsed"] for x in good) / 3600), float(max(x["elapsed"] for x in good) / 3600)],
               mem_gb=[float(min(x["mem"] for x in good if x["mem"]) / 1e9), float(max(x["mem"] for x in good if x["mem"]) / 1e9)],
               by_cpu=[dict(cpu=n, tasks=len(v), median_h=float(np.median(v) / 3600)) for n, v in sorted(cpus.items())], jobs=sorted({x["job"].split("_")[0] for x in good}))
    p = os.path.join(OUT, "e56.json")
    json.dump(res, open(p, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))


def d18_arrays(path=None):
    """いまの表(D18)の節ごとの status と tau_valid を {節: (status, tau_valid)} の引き方で返す(配列のまま)。"""
    out = {}
    with np.load(path or os.path.join(OUT, "reftab8.npz")) as z:
        for p_, tg in zip(R.PIECES, ("p1", "p0", "m1", "m2")):
            out[int(p_)] = (z["status_" + tg], z["tau_valid_" + tg])
    return out


def part_wall(d, dpilot):
    k, s, t, c, caps, _ = read_nodes(d)
    tab = d18_arrays()
    st0 = np.array([tab[int(a[0])][0][a[1], a[2], a[3], a[4]] for a in k])
    tv0 = np.array([tab[int(a[0])][1][a[1], a[2], a[3], a[4]] for a in k])
    w, full = s == 1, s == 0
    tmax = float(R.TAU_GRID[-1])
    lf = R.LF_NODES[k[:, 3]]

    def cross(m):
        return dict(nodes=int(m.sum()), d18_full=int((m & (st0 == 0)).sum()), d18_part=int((m & (st0 == 1)).sum()), d18_other=int((m & ~np.isin(st0, (0, 1))).sum()))

    wp = w & (st0 == 1)
    res = dict(d18_counts={str(int(v)): int((st0 == v).sum()) for v in np.unique(st0)}, new_full=cross(full), new_wall=cross(w),
               wall_d18_part=dict(nodes=int(wp.sum()), new_longer=int((wp & (t > tv0 * 1.0001)).sum()), same=int((wp & (np.abs(t - tv0) <= tv0 * 1e-4)).sum()), d18_longer=int((wp & (tv0 > t * 1.0001)).sum())),
               either_full=int((full | (st0 == 0)).sum()), neither_full=int((~full & (st0 != 0)).sum()),
               neither_full_best_tau_ge_0p1=int((~full & (st0 != 0) & (np.maximum(t, tv0) >= 0.1)).sum()),
               wall_d18_full_by_log10f=[dict(lo=float(a), hi=float(b), wall=int((w & (lf >= a) & (lf < b)).sum()), d18_full=int((w & (st0 == 0) & (lf >= a) & (lf < b)).sum()))
                                        for a, b in zip([8, 10, 12, 14, 16, 18], [10, 12, 14, 16, 18, 20.6])])
    # 見本(E55、Hoffman2、上限 900 秒)の節: 上限 300 秒(この 1 回目)の結果と比べる
    kp, sp, tp, cp, capp, _ = read_nodes(dpilot)
    idx = {tuple(int(x) for x in a): i for i, a in enumerate(k)}
    ii = np.array([idx[tuple(int(x) for x in a)] for a in kp])
    s3, t3 = s[ii], t[ii]
    w3 = s3 == 1
    res["pilot"] = dict(nodes=int(len(kp)), cap_pilot=capp, cap_pass1=caps, pass1_full=int((s3 == 0).sum()), pass1_wall=int(w3.sum()),
                        pass1_wall_pilot_full=int((w3 & (sp == 0)).sum()), pass1_wall_pilot_wall=int((w3 & (sp == 1)).sum()),
                        pass1_full_pilot_wall=int(((s3 == 0) & (sp == 1)).sum()),
                        pilot_full_secs=sorted(float(x) for x in cp[w3 & (sp == 0)]),
                        both_wall_tau=[dict(key=[int(x) for x in kp[i]], tau_300=float(t3[i]), tau_900=float(tp[i])) for i in np.nonzero(w3 & (sp == 1))[0]],
                        both_wall_gain_ge_10x=int((w3 & (sp == 1) & (tp >= 10 * np.maximum(t3, 1e-300))).sum()), both_wall_gain_lt_2x=int((w3 & (sp == 1) & (tp < 2 * t3)).sum()))
    p = os.path.join(OUT, "e56.json")
    dd = json.load(open(p))
    dd["wall"] = res
    json.dump(dd, open(p, "w"), indent=1, ensure_ascii=False)
    q = dict(res)
    q["pilot"] = {a: b for a, b in res["pilot"].items() if a != "both_wall_tau"}
    print(json.dumps(q, indent=1, ensure_ascii=False))
    for r in sorted(res["pilot"]["both_wall_tau"], key=lambda r: r["tau_300"]):
        print(r["key"], "%.2e -> %.2e" % (r["tau_300"], r["tau_900"]))


def chi_curve(key, LT):
    """表の準位の時刻 LT から、スピンの曲線 chi(tau) を G_LT の時刻で作る(包絡だけ。戻り RZ は入れない)。"""
    a, sig, f, M, cs, chi0 = R.node_params(*[int(x) for x in key])
    lt = np.where(np.isfinite(LT), LT, np.inf)
    n = np.searchsorted(np.sort(lt), R.G_LT, side="right")
    b = np.where(n > 0, R.P8[np.clip(n - 1, 0, len(R.P8) - 1)], 0.0)
    return R.chi_of_w(R.w_of_b(b, int(key[0]), sig), cs)


def part_diff(d):
    tags = dict(zip([int(p_) for p_ in R.PIECES], ("p1", "p0", "m1", "m2")))
    with np.load(os.path.join(OUT, "reftab8.npz")) as z:
        tab = {p_: (z["status_" + tg], z["RZ_" + tg], z["LT_" + tg]) for p_, tg in tags.items()}
    dR, dL, nanR, nanL, piece, al, lf, dC, dCe = [], [], [], [], [], [], [], [], []
    for f in sorted(glob.glob(os.path.join(d, "build8_*.npz"))):
        z = np.load(f, allow_pickle=True)
        k, s, RZ, LT = z["key"], z["status"], z["RZ"], z["LT"]
        for i in np.nonzero(s == 0)[0]:
            a = k[i]
            st0, RZ0, LT0 = tab[int(a[0])]
            j = (a[1], a[2], a[3], a[4])
            if st0[j] != 0:
                continue
            r0, l0 = RZ0[j], LT0[j]
            mr, ml = np.isfinite(RZ[i]) & np.isfinite(r0), np.isfinite(LT[i]) & np.isfinite(l0)
            dR.append(float(np.max(np.abs(RZ[i][mr] - r0[mr]))) if mr.any() else 0.0)
            dL.append(float(np.max(np.abs(LT[i][ml] - l0[ml]))) if ml.any() else 0.0)
            nanR.append(int((np.isfinite(RZ[i]) != np.isfinite(r0)).sum())), nanL.append(int((np.isfinite(LT[i]) != np.isfinite(l0)).sum()))
            piece.append(int(a[0])), al.append(float(R.A_NODES[a[1]])), lf.append(float(R.LF_NODES[a[3]]))
            c1, c0 = chi_curve(a, LT[i]), chi_curve(a, l0)
            dC.append(float(np.max(np.abs(c1 - c0)))), dCe.append(float(c1[-1] - c0[-1]))
    dR, dL, nanR, nanL, piece, al, lf, dC, dCe = map(np.array, (dR, dL, nanR, nanL, piece, al, lf, dC, dCe))
    qs = ("0.5", "0.9", "0.99", "1")

    def summ(m):
        return dict(nodes=int(m.sum()), dchi_max={q: float(np.quantile(dC[m], float(q))) for q in qs}, dchi_max_gt_0p01=int((dC[m] > 0.01).sum()), dchi_max_gt_0p05=int((dC[m] > 0.05).sum()),
                    dchi_max_gt_0p1=int((dC[m] > 0.1).sum()), dchi_end_abs={q: float(np.quantile(np.abs(dCe[m]), float(q))) for q in qs}, dchi_end_gt_0p01=int((np.abs(dCe[m]) > 0.01).sum()),
                    dchi_end_gt_0p05=int((np.abs(dCe[m]) > 0.05).sum()), dRZ={q: float(np.quantile(dR[m], float(q))) for q in qs}, dLT={q: float(np.quantile(dL[m], float(q))) for q in qs},
                    dRZ_gt_0p01=int((dR[m] > 0.01).sum()), dRZ_gt_0p1=int((dR[m] > 0.1).sum()), dLT_gt_0p1=int((dL[m] > 0.1).sum()), dLT_gt_1=int((dL[m] > 1).sum()))

    res = dict(all=summ(np.ones(len(dR), bool)), nan_pattern_differs=dict(RZ=int((nanR > 0).sum()), LT=int((nanL > 0).sum())),
               by_piece=[dict(piece=int(v), **summ(piece == v)) for v in np.unique(piece)],
               by_alpha=[dict(lo=a, hi=b, **summ((al >= a) & (al < b))) for a, b in zip([0, 0.05, 0.1, 0.2, 0.3], [0.05, 0.1, 0.2, 0.3, 0.51])],
               by_log10f=[dict(lo=a, hi=b, **summ((lf >= a) & (lf < b))) for a, b in zip([8, 10, 12, 14, 16, 18], [10, 12, 14, 16, 18, 20.6])])
    p = os.path.join(OUT, "e56.json")
    dd = json.load(open(p))
    dd["diff"] = res
    json.dump(dd, open(p, "w"), indent=1, ensure_ascii=False)
    for nm, rows in (("all", [res["all"]]), ("piece", res["by_piece"]), ("alpha", res["by_alpha"]), ("log10f", res["by_log10f"])):
        for r in rows:
            print(nm, r.get("piece", ""), r.get("lo", ""), r.get("hi", ""), "nodes", r["nodes"], "dchi_max q50 %.4f q90 %.4f q99 %.4f max %.3f" % tuple(r["dchi_max"][q] for q in qs),
                  ">0.01:", r["dchi_max_gt_0p01"], ">0.05:", r["dchi_max_gt_0p05"], ">0.1:", r["dchi_max_gt_0p1"], "| end >0.01:", r["dchi_end_gt_0p01"], ">0.05:", r["dchi_end_gt_0p05"])


def part_pick(d, out, n=40, seed=56, flo=16.0, fhi=99.0):
    k, s, t, c, caps, _ = read_nodes(d)
    m = (s == 1) & (R.LF_NODES[k[:, 3]] >= flo) & (R.LF_NODES[k[:, 3]] < fhi)
    cand = k[m][np.lexsort(k[m].T[::-1])]                 # 並びを決めてから選ぶ(読んだファイルの順によらない)
    sel = cand[np.random.default_rng(seed).choice(len(cand), n, replace=False)]
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "build8_nodes.npy"), sel)
    print(len(cand), "candidates,", n, "picked ->", os.path.join(out, "build8_nodes.npy"))
    for a in sel:
        print(list(map(int, a)), "alpha %.4f log10f %.2f" % (R.A_NODES[a[1]], R.LF_NODES[a[3]]))


def part_long(d, dlong):
    k, s, t, c, caps, _ = read_nodes(d)
    kl, sl, tl, cl, capl, _ = read_nodes(dlong)
    idx = {tuple(int(x) for x in a): i for i, a in enumerate(k)}
    ii = np.array([idx[tuple(int(x) for x in a)] for a in kl])
    rows = [dict(key=[int(x) for x in kl[j]], alpha=float(R.A_NODES[kl[j][1]]), log10_f=float(R.LF_NODES[kl[j][3]]), status=int(sl[j]), secs=float(cl[j]), tau_pass1=float(t[ii[j]]), tau_long=float(tl[j]))
            for j in range(len(kl))]
    full = sl == 0
    res = dict(nodes=int(len(kl)), cap_long=capl, cap_pass1=caps, n_full=int(full.sum()), n_wall=int((sl == 1).sum()), n_error=int((sl == 2).sum()),
               full_secs=sorted(float(x) for x in cl[full]), wall_gain_lt_2x=int(((sl == 1) & (tl < 2 * t[ii])).sum()), wall_gain_ge_10x=int(((sl == 1) & (tl >= 10 * t[ii])).sum()),
               core_h=float(cl.sum() / 3600), rows=rows)
    p = os.path.join(OUT, "e56.json")
    dd = json.load(open(p))
    dd["long" if os.path.basename(os.path.normpath(dlong)) == "wm_long40" else os.path.basename(os.path.normpath(dlong))] = res
    json.dump(dd, open(p, "w"), indent=1, ensure_ascii=False)
    print(json.dumps({a: b for a, b in res.items() if a != "rows"}, indent=1))
    for r in sorted(rows, key=lambda r: (r["status"], r["secs"])):
        print(r["key"], "a %.3f f %.2f status %d %6.0f s  tau %.2e -> %.2e" % (r["alpha"], r["log10_f"], r["status"], r["secs"], r["tau_pass1"], r["tau_long"]))


def part_stuck(out, wall, keys):
    import subprocess
    import wmtab as W
    os.makedirs(out, exist_ok=True)
    env = dict(os.environ, NL_MAX_WALL_SEC=str(wall), NL_DIAG="1", NL_PROGRESS_SEC="120", WM_SRC_DIR=W.SRC, NL_GW_KERR_DIR=W.KDIR, OPENBLAS_NUM_THREADS="1", JULIA_NUM_THREADS="1", OMP_NUM_THREADS="1")
    procs = []
    for key in keys:
        d = os.path.join(out, W.node_tag(key))
        jf = os.path.join(out, W.node_tag(key) + ".tsv")
        open(jf, "w").write("\t".join(W.node_args(key, d)) + "\n")
        procs.append(subprocess.Popen(["julia", "--project=" + W.ENV, os.path.join(HERE, "e36_wm_batch.jl"), jf], stdout=open(os.path.join(out, W.node_tag(key) + ".log"), "w"), stderr=subprocess.STDOUT, env=env))
    for q in procs:
        q.wait()


if __name__ == "__main__":
    if len(sys.argv) >= 5 and sys.argv[1] == "stuck":
        part_stuck(sys.argv[2], int(sys.argv[3]), [tuple(int(x) for x in a.split(",")) for a in sys.argv[4:]])
    elif len(sys.argv) >= 4 and sys.argv[1] == "pick":
        part_pick(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 40, flo=float(sys.argv[5]) if len(sys.argv) > 5 else 16.0, fhi=float(sys.argv[6]) if len(sys.argv) > 6 else 99.0)
    elif len(sys.argv) >= 4 and sys.argv[1] == "long":
        part_long(sys.argv[2], sys.argv[3])
    elif len(sys.argv) >= 3 and sys.argv[1] == "diff":
        part_diff(sys.argv[2])
    elif len(sys.argv) >= 3 and sys.argv[1] == "count":
        part_count(sys.argv[2])
    elif len(sys.argv) >= 4 and sys.argv[1] == "wall":
        part_wall(sys.argv[2], sys.argv[3])
    else:
        print(__doc__)
