"""E40: 公開コード(Witte & Mummery の Axion_SR)の、重力波の率の Teukolsky の表を調べる(2026-11-30、ユーザー「Teukolskyの方が正しいんじゃない?」
「Teukolsky に切り替える」)。

公開コードには、重力波の率が二通りある: 平らな時空の式(--gw_model nonrel、E37 で独立に確かめた)と、Kerr 時空で源つきの Teukolsky 方程式を
解いた表(--gw_model rel。rate_sve/gw_kerr/<種類>_<準位>_<準位>.dat。Numerics/gw_kerr_build.jl が作る)。表は対ごとに、alpha とスピンの格子の上の
Gamma_kerr、平らな時空の値 Gamma_nr、比、準位の Leaver の振動数、地平線への流れ Gamma_H、点ごとの印(ok・noisy・broad・fail)を持つ。

ここで調べること(公開コードの表の値そのものはリポジトリに写さない。残すのは、比の幅や数などの要約 out/e40.json):
  ratios   主な過程で、Kerr / 平らな時空 の比が alpha とスピンでどう変わるか
  status   表の点の印の数と、消滅の表で印が ok の alpha の範囲
  limit    遷移の表で、いちばん小さい alpha(0.03)・スピン 0.01 での比(平らな時空の式に戻るか)
  missing  競い合う準位(l = m <= 4 の列)から、育つ主な準位(211・322・433・544)への遷移と、同じ列の中の遷移のうち、表のない対
  built    e40_gw_kerr_build.jl で作り足した表(Refs/code/gw_kerr_ext)の数と印、公開コードに付いてきた表との比べ
  mixing   付いてきた表だけで --gw_model rel で解いた解(E35 の 3 点)で、表のある対とない対がまざることの効き
  repro    作り足しの手順の確かめ(付いてきた表の一つを同じ手順で作り直して比べる)
実行: cd research && ~/miniforge3/bin/python3 calc/e40_kerr_tables.py all
"""
import collections
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out")
ORIG = os.path.join(HERE, "..", "..", "Refs", "code", "Axion_SR", "src", "rate_sve", "gw_kerr")
EXT = os.path.join(HERE, "..", "..", "Refs", "code", "gw_kerr_ext")
import sr  # noqa: E402

ALPHAS = (0.1, 0.2, 0.3, 0.4)
MAIN = [(2, 1, 1), (3, 2, 2), (4, 3, 3), (5, 4, 4)]


def lab(k):
    return "%d%d%d" % k if max(k) < 10 else "%d-%d-%d" % k


def parse_name(f):
    m = re.match(r"(ann|tr)_(\d+)-(\d+)-(\d+)_(\d+)-(\d+)-(\d+)\.dat$", f)
    if not m:
        return None
    g = [int(x) for x in m.groups()[1:]]
    return m.group(1), tuple(g[:3]), tuple(g[3:])


def read(path):
    """表の行: (alpha, a, Gamma_kerr, Gamma_nr, ratio, ..., Gamma_H) の配列と、印のリスト。"""
    rows, st = [], []
    for ln in open(path):
        if ln.startswith("#") or not ln.strip():
            continue
        c = ln.split()
        try:
            v = [float(x) for x in c[:11]]
        except ValueError:
            continue
        rows.append(v)
        st.append((c[13] if len(c) > 13 else "ok").split(":")[0])
    return np.array(rows).reshape(-1, 11), np.array(st)


def tables(d):
    return {parse_name(f): os.path.join(d, f) for f in sorted(os.listdir(d)) if parse_name(f)}


def save_part(key, val):
    path = os.path.join(OUT, "e40.json")
    d = json.load(open(path)) if os.path.exists(path) else {}
    d[key] = val
    json.dump(d, open(path, "w"), indent=1, default=float)


def ratio_ranges(path, alphas=ALPHAS):
    """alpha ごと(格子のいちばん近い値)の、印が ok・broad の点での比の最小と最大(スピンについて)。"""
    a, st = read(path)
    good = np.isin(st, ("ok", "broad")) & np.isfinite(a[:, 4])
    al = np.unique(np.round(a[:, 0], 6))
    out = []
    for A in alphas:
        aa = al[np.argmin(abs(al - A))]
        m = (np.abs(a[:, 0] - aa) < 1e-6) & good
        ms = (np.abs(a[:, 0] - aa) < 1e-6)
        out.append(dict(alpha=float(aa), n_ok=int(m.sum()), n=int(ms.sum()), min=float(a[m, 4].min()) if m.any() else None, max=float(a[m, 4].max()) if m.any() else None))
    return out


def part_ratios():
    T = tables(ORIG)
    chans = [("tr", (3, 2, 2), (2, 1, 1)), ("tr", (4, 3, 3), (3, 2, 2)), ("tr", (5, 3, 3), (3, 2, 2)), ("tr", (5, 4, 4), (4, 3, 3)),
             ("ann", (2, 1, 1), (2, 1, 1)), ("ann", (3, 2, 2), (3, 2, 2)), ("ann", (4, 3, 3), (4, 3, 3)), ("ann", (5, 4, 4), (5, 4, 4)), ("ann", (3, 2, 2), (4, 3, 3))]
    out = []
    for key in chans:
        r = ratio_ranges(T[key])
        out.append(dict(kind=key[0], a=lab(key[1]), b=lab(key[2]), ranges=r))
        print("%-3s %s %s:" % (key[0], lab(key[1]), lab(key[2])), " | ".join("a=%.2f: %s (%d/%d ok)" % (x["alpha"], "%.3g-%.3g" % (x["min"], x["max"]) if x["min"] is not None else "-", x["n_ok"], x["n"]) for x in r))
    save_part("ratios", out)


def part_status():
    T = tables(ORIG)
    cnt = collections.Counter()
    okr = []
    for (kind, a, b), p in T.items():
        r, st = read(p)
        for s in st:
            cnt[kind + ":" + s] += 1
        if kind == "ann" and a == b:
            al = np.unique(np.round(r[:, 0], 6))
            allok = [float(x) for x in al if np.all(st[np.abs(r[:, 0] - x) < 1e-6] == "ok")]
            okr.append(dict(pair=lab(a) + " x " + lab(b), alpha_all_ok_min=min(allok) if allok else None, alpha_all_ok_max=max(allok) if allok else None, alpha_grid_min=float(al.min()), alpha_grid_max=float(al.max())))
    out = dict(tables=dict(tr=sum(k[0] == "tr" for k in T), ann=sum(k[0] == "ann" for k in T)), points=dict(cnt), annihilation_all_ok=okr,
               annihilation_pairs=sorted(lab(a) + " x " + lab(b) for (kind, a, b) in T if kind == "ann"))
    save_part("status", out)
    print(json.dumps({k: v for k, v in out.items() if k != "annihilation_pairs"}, indent=1))


def part_limit():
    T = tables(ORIG)
    vals = []
    for (kind, a, b), p in T.items():
        if kind != "tr":
            continue
        r, st = read(p)
        if not len(r):
            continue
        amin = r[:, 0].min()
        m = (np.abs(r[:, 0] - amin) < 1e-9) & (r[:, 1] < 0.02) & np.isfinite(r[:, 4])
        if m.any():
            vals.append((float(amin), float(r[m, 4][0])))
    x = np.array([v[1] for v in vals])
    out = dict(tables=len(vals), alpha_min=sorted({round(v[0], 4) for v in vals}), median=float(np.median(x)), min=float(x.min()), max=float(x.max()),
               within_1pct=int((np.abs(x - 1) < 0.01).sum()), within_5pct=int((np.abs(x - 1) < 0.05).sum()))
    save_part("limit", out)
    print(out)


def needed():
    """作り足す遷移の対: 優先 1 = l = m <= 4 の列の準位(n <= 8)から 211・322・433・544 へ、優先 2 = 同じ列の中、優先 3 = 列の n = 9--12 から主な準位へ。"""
    om = lambda k: sr.omega_over_mu(0.2, k[0], k[1], k[2], 0.5)                                    # noqa: E731
    lad = {m: [(n, m, m) for n in range(m + 1, 9)] for m in range(1, 5)}
    p1 = sorted({(k, j) for L in lad.values() for k in L for j in MAIN if k != j and om(k) > om(j)})
    p2 = sorted({(k, j) for L in lad.values() for k in L for j in L if k != j and om(k) > om(j)} - set(p1))
    p3 = sorted({((n, m, m), j) for m in range(1, 5) for n in range(9, 13) for j in MAIN if om((n, m, m)) > om(j)})
    return dict(p1=p1, p2=p2, p3=p3)


def part_missing():
    T = tables(ORIG)
    has = lambda a, b: ("tr", a, b) in T or ("tr", b, a) in T                                         # noqa: E731
    out = {}
    for nm, prs in needed().items():
        miss = [p for p in prs if not has(*p)]
        out[nm] = dict(pairs=len(prs), missing=len(miss), missing_list=[lab(a) + ">" + lab(b) for a, b in miss], existing_list=[lab(a) + ">" + lab(b) for a, b in prs if has(a, b)])
        print(nm, out[nm]["pairs"], "pairs,", out[nm]["missing"], "missing")
    # 列ごとに、322 への遷移の表がある n
    out["to_322_by_ladder"] = {str(m): [n for n in range(m + 1, 21) if has((n, m, m), (3, 2, 2))] for m in range(2, 5)}
    save_part("missing", out)
    print(out["to_322_by_ladder"])


def part_built():
    """作り足した表の数と印。遷移の表は alpha 31 x スピン 12 = 372 点。372 点そろった表だけを「できた」と数える(作っている途中の表は別に数える)。"""
    if not os.path.isdir(EXT):
        print("no", EXT)
        return
    FULL = 372
    T0, T1 = tables(ORIG), tables(EXT)
    rows = {k: read(T1[k]) for k in T1 if k not in T0}
    new = [k for k in rows if len(rows[k][0]) >= FULL]
    part = [k for k in rows if len(rows[k][0]) < FULL]
    cnt = collections.Counter()
    fa = []                                                       # 印が fail の点の alpha(表の端にあるかを見る)
    for k in new:
        for r_, s_ in zip(rows[k][0], rows[k][1]):
            cnt[s_] += 1
            if s_ == "fail":
                fa.append(float(r_[0]))
    fa = np.array(fa)
    fail_where = dict(alpha_le_0p035=int((fa <= 0.035).sum()), alpha_ge_1p7=int((fa >= 1.7).sum()), other=int(((fa > 0.035) & (fa < 1.7)).sum()))
    nd = needed()
    done = set(T0) | set(new)
    has = lambda a, b: ("tr", a, b) in done or ("tr", b, a) in done                                   # noqa: E731
    secs = []
    for f in sorted(os.listdir(os.path.join(OUT, "work", "e40"))) if os.path.isdir(os.path.join(OUT, "work", "e40")) else []:
        if f.startswith("build") and f.endswith(".log") and "repro" not in f:
            secs += [float(ln.split()[-2]) for ln in open(os.path.join(OUT, "work", "e40", f)) if ln.startswith("done")]
    out = dict(original=len(T0), new_complete=len(new), new_in_progress=len(part), in_progress_list=sorted(lab(k[1]) + ">" + lab(k[2]) for k in part), new_points=dict(cnt), fail_where=fail_where, still_missing={nm: int(sum(not has(*p) for p in prs)) for nm, prs in nd.items()},
               pairs_needed={nm: len(prs) for nm, prs in nd.items()}, build_secs=dict(n=len(secs), mean=float(np.mean(secs)) if secs else None, min=float(min(secs)) if secs else None, max=float(max(secs)) if secs else None))
    # 作り足した表が、付いてきた表と同じ傾向か: 322 への遷移の比を、列 m = 3 の n ごとに
    cmp_ = []
    for n in range(4, 13):
        key = ("tr", (n, 3, 3), (3, 2, 2))
        if key in done:
            r = ratio_ranges(T1[key], alphas=(0.03, 0.2, 0.4))
            cmp_.append(dict(level=lab((n, 3, 3)), new=key not in T0, ranges=r))
    out["m3_to_322"] = cmp_
    save_part("built", out)
    print(json.dumps({k: v for k, v in out.items() if k != "m3_to_322"}, indent=1))
    for c in cmp_:
        print(c["level"], "new" if c["new"] else "orig", " | ".join("a=%.2f: %.3f-%.3f" % (x["alpha"], x["min"], x["max"]) for x in c["ranges"] if x["min"] is not None))


def part_mixing():
    """公開コードの --gw_model rel は、Teukolsky の表がある対だけ率を掛け替え、表のない対は平らな時空の式のままにする。付いてきた表だけで解いた
    解(E35 の 3 点。Refs/code/wm_runs_pts/pid<番号>/N8rel)と、平らな時空の式の解(同 N8)で、l = m の列の準位の占有の最大を並べ、その準位から
    322・433 への遷移の表が付いてきた表にあるかを添える。"""
    import e35_wm_points as E35
    import e39_level_growth as G
    T = tables(ORIG)
    has = lambda a, b: ("tr", a, b) in T or ("tr", b, a) in T                                         # noqa: E731
    cross = {r["pid"]: r for r in json.load(open(os.path.join(OUT, "e35.json"))).get("cross", [])}
    out = []
    for pt in E35.points():
        rr = {nm: G.read_run(E35.run_dir(pt, nm)) for nm in ("N8", "N8rel")}
        if rr["N8rel"] is None or rr["N8"] is None:
            continue
        row = dict(pid=pt["pid"], piece=pt["piece"], alpha=pt["alpha"], log10_f=float(np.log10(pt["f"])), T_end={nm: float(r["t"][-1]) for nm, r in rr.items()},
                   drop_yr={nm: cross.get(pt["pid"], {}).get(nm) for nm in ("direct", "N8", "N8rel")}, levels=[])
        top = {nm: sorted(((float(r["u"][i].max()), k) for i, k in enumerate(r["modes"])), reverse=True)[:5] for nm, r in rr.items()}
        row["top"] = {nm: [dict(level=lab(k), u_max=u) for u, k in v] for nm, v in top.items()}
        for m in (2, 3, 4):
            for n in range(m + 1, 9):
                k = (n, m, m)
                u = {nm: float(r["u"][r["modes"].index(k)].max()) for nm, r in rr.items()}
                if max(u.values()) < 1e-12:
                    continue
                row["levels"].append(dict(level=lab(k), u_max=u, table_to_322=bool(has(k, (3, 2, 2))) if k != (3, 2, 2) else None, table_to_433=bool(has(k, (4, 3, 3))) if k != (4, 3, 3) else None))
        out.append(row)
        print("pid %d a %.3f lf %.2f drop %s" % (row["pid"], row["alpha"], row["log10_f"], row["drop_yr"]))
        for x in row["levels"]:
            print("   %-5s N8 %.1e  N8rel %.1e  table to 322: %s  to 433: %s" % (x["level"], x["u_max"]["N8"], x["u_max"]["N8rel"], x["table_to_322"], x["table_to_433"]))
    save_part("mixing", out)


def part_repro():
    """作り足しの手順(e40_gw_kerr_build.jl)の確かめ: 公開コードに付いてきた表の一つを、同じ手順で別の場所(Refs/code/gw_kerr_ext_test)に作り直し、
    付いてきた表と比べる。"""
    TEST = os.path.join(HERE, "..", "..", "Refs", "code", "gw_kerr_ext_test")
    T0, T1 = tables(ORIG), (tables(TEST) if os.path.isdir(TEST) else {})
    out = []
    for key in sorted(set(T0) & set(T1)):
        a, sa = read(T0[key])
        b, sb = read(T1[key])
        ka = {(round(r[0], 6), round(r[1], 6)): (r, s) for r, s in zip(a, sa)}
        kb = {(round(r[0], 6), round(r[1], 6)): (r, s) for r, s in zip(b, sb)}
        com = sorted(set(ka) & set(kb))
        good = [g for g in com if ka[g][1] in ("ok", "broad") and kb[g][1] in ("ok", "broad")]
        rel = np.array([abs(kb[g][0][2] / ka[g][0][2] - 1.0) for g in good])
        rat = np.array([abs(kb[g][0][4] / ka[g][0][4] - 1.0) for g in good])
        out.append(dict(pair=key[0] + " " + lab(key[1]) + " " + lab(key[2]), points_orig=len(ka), points_new=len(kb), common=len(com), compared=len(good),
                        same_status=int(sum(ka[g][1] == kb[g][1] for g in com)), max_rel_Gamma_kerr=float(rel.max()) if len(rel) else None, median_rel_Gamma_kerr=float(np.median(rel)) if len(rel) else None,
                        max_rel_ratio=float(rat.max()) if len(rat) else None))
        print(out[-1])
    save_part("repro", out)


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    parts = dict(ratios=part_ratios, status=part_status, limit=part_limit, missing=part_missing, built=part_built, mixing=part_mixing, repro=part_repro)
    if part == "all":
        for f in parts.values():
            f()
    elif part in parts:
        parts[part]()
    else:
        raise SystemExit(__doc__)
