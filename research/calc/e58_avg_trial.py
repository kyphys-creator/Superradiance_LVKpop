"""E58: 公開コードの写しに足した「平均で進める切り替え」の試しと、つり合いの点との比べ(2026-12-06、ユーザー「本計算で使っていたコードに平均で進めるオプションを
つけてやる方がよくない?」「ほかの節でも試す」「直して試す」「測り直す」「1 節で試す」)。

写し(git に入れない): Refs/code/wm_avg/src(NL_AVG=1 で平均の跳び)、Refs/code/wm_avg_fp/src(さらに NL_AVG_FP=1 でつり合いの点の診断)。
  avg <平均ありの結果> <平均なしの結果>   : 節ごとに、終わり方・時間・届いた mu T・跳びの回数と、共通の範囲でのスピンの曲線の差(表の目盛り)
  conv <結果 A> <結果 B>                 : 節ごとに、arXiv:2611.15865 の BH の収束の判定(スピン 1%、時刻のずれ |ln(t'/t)| <= 0.26)
  convraw <出力 A> <出力 B> [t0]         : 公開コードの出力そのもの 2 本を、同じ判定(スピンと質量)で比べる
  one <出力のフォルダ>                   : 1 節の実行の run.log から、跳びの回数・跳んだ時刻・終わりのスピンと質量
  off <切り替えなしの出力の親> <元の出力の親> : 切り替えを入れた写しを NL_AVG なしで流すと、元のコードと出力が同じか
  owncmp <節> <出力のフォルダ> <t [yr]>   : 終わりまで届いた出力のスピンを、自前の 8 準位のコードと比べる(t の前と後)
  fp <出力のフォルダの親>                : NL_AVG_FP=1 の run.log から、最初の区間での「振動の平均」と「つり合いの点」の BH の変化の速さ、固有値
出力は out/e58.json。実行: research/calc から。公開コードの値は写さない。
"""
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out")
import reftab8 as R  # noqa: E402
from e57_stuck_compare import read_wm, tag  # noqa: E402


def _save(name, res):
    p = os.path.join(OUT, "e58.json")
    d = json.load(open(p)) if os.path.exists(p) else {}
    d[name] = res
    json.dump(d, open(p, "w"), indent=1, ensure_ascii=False)


def _nodes(d):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "build8_0*.npz"))):
        with np.load(f, allow_pickle=True) as z:
            for i, k in enumerate(z["key"]):
                out[tuple(int(x) for x in k)] = dict(LT=z["LT"][i], status=int(z["status"][i]), tau=float(z["tau_valid"][i]), secs=float(z["secs"][i]))
    return out


def part_avg(davg, dref):
    """平均の切り替えを入れた解き直し(davg)を、入れない解き直し(dref)と比べる。スピンの曲線は表の準位の時刻 LT から作る(e56 の chi_curve)。"""
    import e56_table_pass1 as E56
    A, B = _nodes(davg), _nodes(dref)
    tg = np.asarray(R.G_LT)
    rows = []
    for k in A:
        a, b = A[k], B.get(k)
        lg = os.path.join(davg, "logs", tag(k) + ".log")
        txt = open(lg, errors="replace").read() if os.path.exists(lg) else ""
        m = re.search(r"avg: (\d+) jumps, (\d+) rejected, (\d+) solver segments", txt)
        r = dict(key=list(k), alpha=float(R.A_NODES[k[1]]), log10_f=float(R.LF_NODES[k[3]]), avg_status=a["status"], avg_secs=a["secs"], avg_tau=a["tau"],
                 jumps=int(m.group(1)) if m else None, rejected=int(m.group(2)) if m else None, nojump=txt.count("avg: no jump"), unstable="solver retcode: Unstable" in txt)
        if b is not None:
            r.update(ref_status=b["status"], ref_secs=b["secs"], ref_tau=b["tau"])
            ca, cb = E56.chi_curve(k, a["LT"]), E56.chi_curve(k, b["LT"])
            ok = 10.0 ** tg <= min(a["tau"], b["tau"]) * 1.00001
            r["common_points"] = int(ok.sum())
            r["dchi_max_common"] = float(np.abs(ca - cb)[ok].max()) if ok.any() else None
            la, lb = np.asarray(a["LT"], float), np.asarray(b["LT"], float)
            fin = np.isfinite(la) & np.isfinite(lb)
            r["lt_both_finite"] = int(fin.sum())
            r["lt_only_one_finite"] = int((np.isfinite(la) ^ np.isfinite(lb)).sum())
            r["lt_maxdiff"] = float(np.abs(la[fin] - lb[fin]).max()) if fin.any() else None
        rows.append(r)
    res = dict(folder=os.path.basename(os.path.normpath(davg)), ref=os.path.basename(os.path.normpath(dref)), nodes=len(rows),
               avg_full=sum(r["avg_status"] == 0 for r in rows), avg_wall=sum(r["avg_status"] == 1 for r in rows), avg_error=sum(r["avg_status"] == 2 for r in rows), avg_unstable=sum(r["unstable"] for r in rows),
               ref_full=sum(r.get("ref_status") == 0 for r in rows), rows=rows)
    _save("avg_" + res["folder"], res)
    print({a: b for a, b in res.items() if a != "rows"})
    for r in sorted(rows, key=lambda r: (r.get("ref_status", 9), r["avg_status"], r["avg_secs"])):
        print(r["key"], "a %.3f f %5.2f | ref %s %6.0f s tau %.2e | avg %d %6.0f s tau %.2e jumps %s rej %s nojump %d | dchi %s (%s pts)" % (
            r["alpha"], r["log10_f"], r.get("ref_status"), r.get("ref_secs", 0), r.get("ref_tau", 0), r["avg_status"], r["avg_secs"], r["avg_tau"], r["jumps"], r["rejected"], r["nojump"],
            "%.4f" % r["dchi_max_common"] if r.get("dchi_max_common") is not None else "-", r.get("common_points")))


def bh_conv(ca, cb, ok, tau=0.26):
    """arXiv:2611.15865 の BH の収束の判定(式 (26)。PDF で確かめた)のスピンの分: 各時刻 t で、|ln(t'/t)| <= tau の t' のうちいちばん近いスピンとの相対差。
    その最大を返す(判定は 1% 以下)。時刻は表の目盛り G_LT(log10 で 0.05 刻み)なので、ずれは目盛り 2 つ分(ln で 0.23)まで。両向きの大きい方。"""
    w = int(tau / (np.log(10.0) * float(R.G_LT[1] - R.G_LT[0])) + 1e-9)
    idx = np.where(ok)[0]
    worst = 0.0
    for x, y in ((ca, cb), (cb, ca)):
        for i in idx:
            j = idx[(idx >= i - w) & (idx <= i + w)]
            worst = max(worst, float(np.min(np.abs(x[i] - y[j])) / max(x[i], 1e-3)))
    return worst


def part_conv(da, db, name=None):
    """2 つの解き直し(または D18 の表: db = "D18")のスピンの曲線を、節ごとに BH の収束の判定で比べる。共通に届いた範囲だけ。"""
    import e56_table_pass1 as E56
    A = _nodes(da)
    if db == "D18":
        tags = dict(zip([int(p_) for p_ in R.PIECES], ("p1", "p0", "m1", "m2")))
        with np.load(os.path.join(OUT, "reftab8.npz")) as z:
            B = {}
            for k in A:
                tg_ = tags[k[0]]
                st = int(z["status_" + tg_][k[1], k[2], k[3], k[4]])
                B[k] = dict(LT=z["LT_" + tg_][k[1], k[2], k[3], k[4]], status=st, tau=float(R.TAU_MAX) if st == 0 else float("nan"))
    else:
        B = _nodes(db)
    tg = np.asarray(R.G_LT)
    rows = []
    for k in A:
        if k not in B or not np.isfinite(B[k]["tau"]):
            continue
        a, b = A[k], B[k]
        ca, cb = E56.chi_curve(k, a["LT"]), E56.chi_curve(k, b["LT"])
        ok = 10.0 ** tg <= min(a["tau"], b["tau"]) * 1.00001
        if not ok.any():
            continue
        rel0 = float(np.max(np.abs(ca - cb)[ok] / np.maximum(ca[ok], 1e-3)))
        rows.append(dict(key=list(k), alpha=float(R.A_NODES[k[1]]), log10_f=float(R.LF_NODES[k[3]]), a_status=a["status"], b_status=b["status"], common_tau=float(min(a["tau"], b["tau"])),
                         spin_change=float(ca[ok][0] - ca[ok][-1]), rel_pointwise=rel0, rel_shift=bh_conv(ca, cb, ok)))
    both = [r for r in rows if r["a_status"] == 0 and r["b_status"] == 0]
    res = dict(a=os.path.basename(os.path.normpath(da)), b=os.path.basename(os.path.normpath(db)), tau_shift=0.26, delta=0.01, nodes=len(rows), both_full=len(both),
               both_full_pass=sum(r["rel_shift"] <= 0.01 for r in both), both_full_pass_pointwise=sum(r["rel_pointwise"] <= 0.01 for r in both),
               all_pass=sum(r["rel_shift"] <= 0.01 for r in rows), rows=rows)
    _save(name or "conv_%s_vs_%s" % (res["a"], res["b"]), res)
    print({x: y for x, y in res.items() if x != "rows"})
    for r in sorted(rows, key=lambda r: (r["a_status"], r["b_status"], -r["rel_shift"])):
        print(r["key"], "a %.3f f %5.2f | status %d/%d common tau %.2e spin change %.4f | rel pointwise %.4f  with shift %.4f %s" % (
            r["alpha"], r["log10_f"], r["a_status"], r["b_status"], r["common_tau"], r["spin_change"], r["rel_pointwise"], r["rel_shift"], "" if r["rel_shift"] <= 0.01 else "FAIL"))


def part_convraw(da, db, t0=None):
    """公開コードの出力そのもの(Time_/Spin_/MassBH_)の 2 本を、BH の収束の判定(スピンと質量、時刻のずれ |ln(t'/t)| <= 0.26)で比べる。log で 2000 点。"""
    ta, _, ca, ma, _ = read_wm(da)
    tb, _, cb, mb, _ = read_wm(db)
    lo = max(ta[ta > 0][0], tb[tb > 0][0], t0 or 0.0)
    hi = min(ta[-1], tb[-1])
    lt = np.linspace(np.log(lo), np.log(hi), 2000)
    w = int(0.26 / (lt[1] - lt[0]))
    out = dict(a=da, b=db, window_yr=[float(lo), float(hi)])
    for nm, (xa, xb) in dict(spin=(ca, cb), mass=(ma, mb)).items():
        ya = np.interp(lt, np.log(np.maximum(ta, 1e-300)), xa)
        yb = np.interp(lt, np.log(np.maximum(tb, 1e-300)), xb)
        point = float(np.max(np.abs(ya - yb) / ya))
        shift = max(float(np.max([np.min(np.abs(x[i] - y[max(0, i - w):i + w + 1])) / x[i] for i in range(len(lt))])) for x, y in ((ya, yb), (yb, ya)))
        out[nm] = dict(end_a=float(xa[-1]), end_b=float(xb[-1]), rel_pointwise=point, rel_shift=shift)
    _save("convraw_%s_vs_%s" % (os.path.basename(os.path.dirname(os.path.normpath(da))), os.path.basename(os.path.dirname(os.path.normpath(db)))), out)
    print(json.dumps(out, indent=1))


def part_one(d):
    txt = open(os.path.join(d, "run.log"), errors="replace").read()
    jumps = [(float(a), float(b)) for a, b in re.findall(r"avg jump \d+: t (\S+) -> (\S+)", txt)]
    lim = re.findall(r"avg jump \d+:.*?limit (.*?)  fac", txt)
    fin = re.search(r"Final:\s+t=(\S+)\s+spin=(\S+)\s+massB=(\S+)", txt)
    ret = re.search(r"solver retcode: (\w+)\s+t_end = (\S+) of (\S+)\s+\[setup (\S+) s, integration (\S+) s, (\d+) steps", txt)
    pr = re.findall(r"progress: wall ([0-9.]+) h  t = ([0-9.e+-]+) of", txt)
    st = re.search(r"Resume from t=([0-9.e+-]+)", txt)
    res = dict(folder=d, jumps=len(jumps), jump_from_yr=[j[0] for j in jumps], jump_to_yr=[j[1] for j in jumps], jump_limit=lim, rejected=txt.count("avg reject"), nojump=txt.count("avg: no jump"),
               retcode=ret.group(1) if ret else None, t_end_yr=float(ret.group(2)) if ret else None, t_max_yr=float(ret.group(3)) if ret else None,
               integration_s=float(ret.group(5)) if ret else None, steps=int(ret.group(6)) if ret else None,
               final_spin=float(fin.group(2)) if fin else None, final_mass=float(fin.group(3)) if fin else None,
               last_progress_wall_h=float(pr[-1][0]) if pr else None, last_progress_t_yr=float(pr[-1][1]) if pr else None, resume_line_t_yr=float(st.group(1)) if st else None)
    _save("one_" + "_".join(os.path.normpath(d).split(os.sep)[-2:]), res)
    print(json.dumps(res, indent=1))


def part_fp(parent):
    rows = []
    for lg in sorted(glob.glob(os.path.join(parent, "*", "run.log"))):
        txt = open(lg, errors="replace").read()
        m0 = re.search(r"avg fp: t = (\S+)\s+window (\S+) yr\s+converged (\w+) after (\d+) iterations, residual (\S+) /yr \(rate scale (\S+)\)\s+active (\d+)", txt)
        if not m0:
            continue
        blk = txt[m0.start():]
        nxt = blk.find("avg fp: t =", 10)
        blk = blk[:nxt] if nxt > 0 else blk
        ma = re.search(r"d ln a/dt\s+cycle mean (\S+)\s+fixed point (\S+)\s+ratio (\S+)", blk)
        mm = re.search(r"d ln M/dt\s+cycle mean (\S+)\s+fixed point (\S+)\s+ratio (\S+)", blk)
        me = re.search(r"largest real part: (\S+) ([+-]) (\S+)im /yr", blk)
        mo = re.search(r"outside the active set at the fixed point: (\S+)\s+growth (\S+) /yr", blk)
        re_, im_ = (float(me.group(1)), float(me.group(3))) if me else (None, None)
        rows.append(dict(node=os.path.basename(os.path.dirname(lg)), t_yr=float(m0.group(1)), window_yr=float(m0.group(2)), converged=m0.group(3) == "true", iterations=int(m0.group(4)),
                         residual_over_scale=float(m0.group(5)) / float(m0.group(6)), active=int(m0.group(7)),
                         dlna_cycle=float(ma.group(1)), dlna_fp=float(ma.group(2)), dlna_ratio=float(ma.group(3)),
                         dlnM_cycle=float(mm.group(1)), dlnM_fp=float(mm.group(2)), dlnM_ratio=float(mm.group(3)),
                         eig_re=re_, eig_im=im_, eig_period_yr=(2 * np.pi / im_ if im_ else None),
                         outside_level=mo.group(1) if mo else None, outside_growth=float(mo.group(2)) if mo else None, windows=txt.count("avg fp: t =")))
    _save("fp_" + os.path.basename(os.path.normpath(parent)), dict(rows=rows))
    for r in rows:
        print(r["node"], "conv", r["converged"], "res/scale %.1e active %d | dlna ratio %.3f dlnM ratio %.3f | eig %s %s period %s | outside %s %.2e" % (
            r["residual_over_scale"], r["active"], r["dlna_ratio"], r["dlnM_ratio"], r["eig_re"], r["eig_im"], r["eig_period_yr"], r["outside_level"], r["outside_growth"] or 0))


def part_off(doff, dorig):
    """切り替えを入れた写しを NL_AVG なしで流した出力(doff)と、元のコードの出力(dorig)が、ファイルの中身まで同じか(Time・Spin・MassBH・States)。"""
    rows = []
    for d in sorted(glob.glob(os.path.join(doff, "p*_a*"))):
        n = os.path.basename(d)
        o = os.path.join(dorig, n)
        same = {}
        for pre in ("Time", "Spin", "MassBH", "States"):
            fa, fb = glob.glob(os.path.join(d, pre + "_*.dat")), glob.glob(os.path.join(o, pre + "_*.dat"))
            same[pre] = bool(fa and fb and open(fa[0], "rb").read() == open(fb[0], "rb").read())
        rows.append(dict(node=n, same=same, all_same=all(same.values()), points=int(len(np.loadtxt(glob.glob(os.path.join(d, "Time_*.dat"))[0])))))
        print(n, rows[-1]["all_same"], same, rows[-1]["points"])
    _save("off_" + os.path.basename(os.path.normpath(doff)), dict(orig=os.path.basename(os.path.normpath(dorig)), nodes=len(rows), all_same=sum(r["all_same"] for r in rows), rows=rows))


def part_owncmp(key, d, tsplit):
    """平均の跳びで終わりまで届いた公開コードの出力(d)のスピンを、自前の 8 準位のコード(kinn.evolveN、対数で等間隔の 600 点)と比べる。tsplit [yr] の前と後で分ける。"""
    import kinn
    import sr
    a, sig, f, M, cs, chi0 = R.node_params(*key)
    mu = a / sr.alpha_of(M, 1.0)
    t, S, chi, Mw, modes = read_wm(d)
    m = t > 0
    te = np.geomspace(1e3, t[m][-1], 600)
    b = kinn.evolveN(R._system(8), M, chi0, mu, f, te[-1], te, max_nfev=50000000)
    to = np.asarray(b.t) / sr.YR
    N = b.y.shape[0] - 2
    chio = b.y[N + 1] / b.y[N] ** 2
    res = dict(key=list(key), folder=d, own_status=int(b.status), own_final_spin=float(chio[-1]), wm_final_spin=float(chi[m][-1]), parts=[])
    for lo, hi in ((1e3, tsplit), (tsplit, t[m][-1])):
        tg = np.geomspace(lo, hi, 2000)
        dd = np.interp(np.log(tg), np.log(t[m]), chi[m]) - np.interp(np.log(tg), np.log(to), chio)
        k = int(np.abs(dd).argmax())
        res["parts"].append(dict(t_lo_yr=lo, t_hi_yr=float(hi), dchi_max=float(np.abs(dd).max()), at_yr=float(tg[k]), dchi_end=float(dd[-1])))
    _save("owncmp_" + "_".join(os.path.normpath(d).split(os.sep)[-2:]), res)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "avg":
        part_avg(a[1], a[2])
    elif a and a[0] == "conv":
        part_conv(a[1], a[2])
    elif a and a[0] == "convraw":
        part_convraw(a[1], a[2], float(a[3]) if len(a) > 3 else None)
    elif a and a[0] == "one":
        part_one(a[1])
    elif a and a[0] == "off":
        part_off(a[1], a[2])
    elif a and a[0] == "owncmp":
        part_owncmp(tuple(int(x) for x in a[1].split(",")), a[2], float(a[3]))
    elif a and a[0] == "fp":
        part_fp(a[1])
    else:
        print(__doc__)
