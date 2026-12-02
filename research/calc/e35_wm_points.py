"""E35: 公開コード(Witte & Mummery の Axion_SR)との照合を、照合の点の見本に広げる(2026-11-30、ユーザー「Witte のコードとの照合を
照合の点の見本に広げます」)。

E33・E34 で公開コードと比べたのは、表の節 48 個だけだった。ここでは、節のあいだの点(現実的な M・mu・年齢)で、
  (a) 束ね直した表から引いた値(単体版と同じ引き方、印 0・1 の年齢)と、前の表から引いた値
  (b) このノートの新しい運動論(印 108・110)の直接の解(E34 の refs_new_all・refs_p1 で解いたもの)
を、公開コードの解と比べる。公開コードは二通りに解く:
  N8   N_max = 8(106 準位、42,102 過程)
  K    N_max = 8 の一覧を、このノートの系と同じ準位(印 108 の点は 10 準位、印 110 の点は 12 準位)に絞ったもの(E33 と同じ絞り方)
  Koff K から重力波の放出を切ったもの(公開コードの --gw_model off。このノートの運動論は重力波の過程を 3 つしか持たないので、
       差が重力波の過程のせいかを切り分ける。E30 と同じ切り分け)
K と N8 の差は準位の打ち切りだけ、直接の解と K の差は同じ準位での二つのコードの差、表と直接の解の差は表の補間の誤差。

見本(points): E34 で直接解いた点から 60 点。区分 0・-1・-2 は照合の点(E25 の refs8)から、範囲の内(alpha >= 0.2、f >= 1e15 GeV)20、
すぐ下(alpha >= 0.2、1e13 <= f < 1e15)10、ほか 10。範囲の内とすぐ下は、新しい運動論で解が変わった点(前の基準の曲線と 0.03 より大きくちがう点)と
変わらなかった点を分けて選ぶ。区分 1(211 から育つ BH)は E34 の refs_p1 の点から、範囲の内 12、すぐ下 4、alpha < 0.119 が 4。
物差し: 約束と同じ(年齢 1e5--1.4e10 yr、時刻のずれ 2% を許した |dchi| の最大)。二つの解がどちらも届いた年齢まで。

公開コードのコードも率の表の値も、このリポジトリには写さない。実行の結果は Refs/code/wm_runs_pts(git に入れない)。

  python3 e35_wm_points.py points            見本の点の一覧を表示する
  python3 e35_wm_points.py run K [並列] [秒]   絞った解を解く(既定 4 並列、1 点 600 秒まで)。K の代わりに Koff で、重力波を切った解
  python3 e35_wm_points.py run N8 [並列] [秒]  N_max = 8 を解く(既定 3 並列、1 点 1500 秒まで。E33 と同じ上限)
  python3 e35_wm_points.py eval              比べる(出力 out/e35.json)
  python3 e35_wm_points.py cross             合わない点で、スピンが落ちる年齢を解ごとに出す(eval のあと。out/e35.json の cross)
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out")
CODE = os.path.join(HERE, "..", "..", "Refs", "code")
RUNS = os.path.join(CODE, "wm_runs_pts")
T_END = 1.4e10                          # yr
T_SAVE0 = 1e3                           # 公開コードが解を書き出し始める年齢(yr。比べるのは 1e5 yr から)
TOL, DT_REL = 0.03, 0.02
SEED = 40
import e32_rebuild as E32  # noqa: E402
import e33_nmax8 as E33  # noqa: E402
import reftab8 as R  # noqa: E402


def points():
    """見本の点: dict(pid, group, piece, M, chi0, mu, f, alpha, levels) のリスト。"""
    rng = np.random.default_rng(SEED)
    out = []
    # 区分 0・-1・-2: E34 の refs_new_all の行(全年齢まで解けて、新しい表に印 0・1 の年齢がある点)
    rows = json.loads(str(np.load(os.path.join(OUT, "work", "e32_refs_new_rows.npz"))["rows"]))
    zr = np.load(os.path.join(OUT, "work", "refs8_merged.npz"))
    ix = {int(p): i for i, p in enumerate(zr["pid"])}
    ok = [r for r in rows if r["status"] == 0 and r.get("new_table", {}).get("max_err_01") is not None]
    below = lambda r: (not r["in_region"]) and r["alpha"] >= R.REGION_A_MIN and 13.0 <= r["log10_f"] < R.REGION_LF_MIN   # noqa: E731
    moved = lambda r: (r.get("new_kinetics_vs_old_reference") or 0.0) > TOL                                                 # noqa: E731
    for nm, sel, k in (("in_changed", lambda r: r["in_region"] and moved(r), 10), ("in_same", lambda r: r["in_region"] and not moved(r), 10),
                       ("below_changed", lambda r: below(r) and moved(r), 6), ("below_same", lambda r: below(r) and not moved(r), 4),
                       ("elsewhere", lambda r: not r["in_region"] and not below(r), 10)):
        cand = sorted([r for r in ok if sel(r)], key=lambda r: r["pid"])
        for j in sorted(rng.choice(len(cand), min(k, len(cand)), replace=False)):
            r = cand[j]
            i = ix[r["pid"]]
            out.append(dict(pid=r["pid"], src="refs8", group=nm, piece=r["piece"], M=float(zr["M"][i]), chi0=float(zr["chi0"][i]), mu=float(zr["mu"][i]), f=float(zr["f"][i]),
                            alpha=r["alpha"], levels=r["levels"]))
    # 区分 1: E34 の refs_p1 の行
    c, _, _ = E32.refs_p1_sample()
    ip = {int(p): i for i, p in enumerate(c["pid"])}
    prow = json.load(open(os.path.join(OUT, "e32_rebuild.json")))["refs_p1"]["rows"]
    okp = [r for r in prow if r["status"] == 0 and r.get("new_table", {}).get("max_err_01") is not None]
    for nm, g, k in (("p1_in", "in_region", 12), ("p1_below", "below_region", 4), ("p1_low_alpha", "alpha_below_0p119", 4)):
        cand = sorted([r for r in okp if r["group"] == g], key=lambda r: r["pid"])
        for j in sorted(rng.choice(len(cand), min(k, len(cand)), replace=False)):
            r = cand[j]
            i = ip[r["pid"]]
            out.append(dict(pid=r["pid"], src="p1", group=nm, piece=1, M=float(c["M"][i]), chi0=float(c["chi0"][i]), mu=float(c["mu"][i]), f=float(c["f"][i]), alpha=r["alpha"],
                            levels=108))
    return out


def run_dir(pt, kind):
    return os.path.join(RUNS, "pid%d" % pt["pid"], kind)


def wm_point(pt, kind, wall):
    """公開コードを点 pt の (M, chi0, alpha, f) で 1.4e10 yr まで解く。kind = "N8" か "K"(このノートの準位に絞る)。"""
    import subprocess
    import time
    import e30_wm_code as W
    d = run_dir(pt, kind)
    if glob.glob(os.path.join(d, "Spin_*.dat")):
        return pt["pid"], kind, "exists", 0.0
    os.makedirs(d, exist_ok=True)
    cmd = ["julia", "--project=" + W.ENV, os.path.join(HERE, "e30_wm_shim.jl"), "--MassBH", repr(pt["M"]), "--SpinBH", repr(pt["chi0"]), "--f_a", "%.6e" % pt["f"],
           "--alpha", repr(pt["alpha"]), "--Nmax", "8"]
    if kind in ("K", "Koff"):
        lv, lst, _ = E33.KSETS["K12" if pt["levels"] == 110 else "K10"]
        cmd += ["--keep_levels", ",".join("-".join(x) for x in lv), "--rate_input", lst]
    if kind == "Koff":                               # 重力波の放出を切る(公開コードの --gw_model off。E30 と同じ切り分け)
        cmd += ["--gw_model", "off"]
    cmd += ["--tau_max", "%.6e" % T_END, "--n_times", "3000", "--t_save_start", "%.3e" % T_SAVE0, "--analytic_jac", "--outdir", os.path.abspath(d)]
    env = dict(os.environ, NL_MAX_WALL_SEC=str(wall))
    env.pop("WM_SRC_DIR", None)
    t0 = time.time()
    try:
        with open(os.path.join(d, "run.log"), "w") as fo:
            r = subprocess.run(cmd, stdout=fo, stderr=subprocess.STDOUT, timeout=wall * 4 + 300, env=env)
        st = "exit %d" % r.returncode
    except subprocess.TimeoutExpired:
        st = "timeout"
    json.dump(dict(pt, kind=kind, wall=wall, secs=time.time() - t0, state=st), open(os.path.join(d, "point.json"), "w"))
    return pt["pid"], kind, st, time.time() - t0


def part_run(kind, nproc, wall, only=None):
    from concurrent.futures import ThreadPoolExecutor
    pts = [p for p in points() if only is None or p["pid"] in only]
    if kind in ("K", "Koff"):
        print("channels kept:", {k: E33.write_k12_list(k) for k in ("K12", "K10")}, flush=True)
    print(len(pts), "points,", nproc, "at a time,", kind, "wall", wall, "s", flush=True)
    with ThreadPoolExecutor(nproc) as ex:
        for pid, kd, st, sec in ex.map(lambda p: wm_point(p, kind, wall), pts):
            print("pid %-9d %-3s %-8s %6.0f s" % (pid, kd, st, sec), flush=True)


def _direct():
    """このノートの新しい運動論の直接の解: pid -> (chi(TG), n_valid)。"""
    out = {}
    for fn in ("e32_refs_new.npz", "e32_refs_p1.npz"):
        with np.load(os.path.join(OUT, "work", fn)) as z:
            for i, p in enumerate(z["pid"]):
                out[int(p)] = (z["chi"][i].astype(float), int(z["n_valid"][i]))
    return out


def part_eval():
    import kinn
    import e25_refs8 as E25
    TG = E25.TG
    lt = np.log(TG)
    inT = (TG >= 1e5) & (TG <= T_END)
    mo, mn, _ = E32._models()
    direct = _direct()
    rows = []
    for pt in points():
        chi_d, nv = direct[pt["pid"]]
        row = dict(pt, log10_f=float(np.log10(pt["f"])), in_region=bool(pt["alpha"] >= R.REGION_A_MIN and pt["f"] >= 10.0 ** R.REGION_LF_MIN))
        args = (np.full(len(TG), pt["M"]), np.full(len(TG), pt["chi0"]), TG, np.full(len(TG), pt["mu"]), np.full(len(TG), pt["f"]))
        sol = {"direct": (chi_d, float(TG[nv - 1]), None)}
        for nm, model in (("tab_new", mn), ("tab_old", mo)):
            c, rg = model(*args)
            sol[nm] = (c, float(TG[-1]), np.isin(rg, (0, 1)))
            row[f"ages_01_{nm}"] = int((inT & np.isin(rg, (0, 1))).sum())
            row[f"ages_5_{nm}"] = int((inT & (rg == 5)).sum())
        for kd in ("N8", "K", "Koff"):
            w = E33.read_wm(run_dir(pt, kd))
            if w is not None:
                sol[kd] = (E33.at(w, TG), float(w["t"][-1]), None)
                row[f"{kd}_T_end"], row[f"{kd}_success"], row[f"{kd}_levels"] = float(w["t"][-1]), w["success"], w["n_levels"]
                pj = os.path.join(run_dir(pt, kd), "point.json")
                row[f"{kd}_secs"] = json.load(open(pj))["secs"] if os.path.exists(pj) else None
        for a, b in (("tab_new", "N8"), ("tab_old", "N8"), ("direct", "N8"), ("K", "N8"), ("tab_new", "K"), ("tab_old", "K"), ("direct", "K"), ("tab_new", "direct"),
                     ("direct", "Koff"), ("Koff", "K")):
            if a not in sol or b not in sol:
                continue
            (ca, ea, ma), (cb, eb, mb) = sol[a], sol[b]
            end = min(ea, eb)
            n = int(np.searchsorted(TG, end * 1.0000001, side="right"))
            if n < 2:
                continue
            d = kinn._tol_dist(TG[:n], ca[:n], cb[:n], DT_REL)
            m = inT[:n].copy()
            if n < len(TG):                          # 途中で終わった解は、終わりの手前(時刻のずれの分)までで比べる
                m &= lt[:n] <= lt[n - 1] - np.log1p(DT_REL)
            for mk in (ma, mb):                      # 表は印 0・1 の年齢だけ
                if mk is not None:
                    m &= mk[:n]
            if not m.any():
                continue
            k = int(np.flatnonzero(m)[np.argmax(d[m])])
            row[f"{a}_vs_{b}"] = dict(max_tol=float(d[m].max()), ages=int(m.sum()), ages_above=int((d[m] > TOL).sum()), T_at_max=float(TG[k]), chi_a=float(ca[k]), chi_b=float(cb[k]),
                                      T_end=float(TG[n - 1]), full=bool(n == len(TG)))
        rows.append(row)
        f = lambda q: "-" if q not in row else "%.3f%s" % (row[q]["max_tol"], "" if row[q]["full"] else "*")   # noqa: E731
        print("%-13s pid %-9d p%2d a %.3f lf %5.2f M %5.1f c0 %.3f | tab-N8 %s | old-N8 %s | dir-N8 %s | K-N8 %s | tab-K %s | dir-K %s | tab-dir %s" % (
            row["group"], row["pid"], row["piece"], row["alpha"], row["log10_f"], row["M"], row["chi0"], f("tab_new_vs_N8"), f("tab_old_vs_N8"), f("direct_vs_N8"), f("K_vs_N8"),
            f("tab_new_vs_K"), f("direct_vs_K"), f("tab_new_vs_direct")), flush=True)

    def summ(q, sel=lambda r: True, need_full=False):
        v = [r for r in rows if sel(r) and q in r and (not need_full or r[q]["full"])]
        y = np.array([r[q]["max_tol"] for r in v])
        return dict(n=len(v), full=int(sum(r[q]["full"] for r in v)), within_0p01=int((y <= 0.01).sum()), within_0p03=int((y <= TOL).sum()), above_0p03=int((y > TOL).sum()),
                    max=float(y.max()) if len(y) else None, median=float(np.median(y)) if len(y) else None,
                    above=[dict(pid=r["pid"], group=r["group"], piece=r["piece"], alpha=r["alpha"], log10_f=r["log10_f"], M=r["M"], chi0=r["chi0"], **r[q]) for r in v if r[q]["max_tol"] > TOL])
    pairs = ["tab_new_vs_N8", "tab_old_vs_N8", "direct_vs_N8", "K_vs_N8", "tab_new_vs_K", "tab_old_vs_K", "direct_vs_K", "tab_new_vs_direct", "direct_vs_Koff", "Koff_vs_K"]
    groups = list(dict.fromkeys(r["group"] for r in rows))
    out = dict(n_points=len(rows), seed=SEED, T_end=T_END, groups={g: int(sum(r["group"] == g for r in rows)) for g in groups},
               runs={kd: dict(done=int(sum(f"{kd}_T_end" in r for r in rows)), reached_end=int(sum(r.get(f"{kd}_T_end", 0) >= T_END * 0.999 for r in rows)),
                              success=int(sum(bool(r.get(f"{kd}_success")) for r in rows)),
                              secs_median=float(np.median([r[f"{kd}_secs"] for r in rows if r.get(f"{kd}_secs")])) if any(r.get(f"{kd}_secs") for r in rows) else None,
                              secs_total=float(sum(r.get(f"{kd}_secs") or 0.0 for r in rows))) for kd in ("N8", "K", "Koff")},
               all={q: summ(q) for q in pairs},
               by_group={g: {q: {k: v for k, v in summ(q, sel=lambda r, g=g: r["group"] == g).items() if k != "above"} for q in pairs} for g in groups},
               by_region={nm: {q: {k: v for k, v in summ(q, sel=sel).items() if k != "above"} for q in pairs}
                          for nm, sel in (("in_region", lambda r: r["in_region"]), ("outside_region", lambda r: not r["in_region"]))},
               by_piece={str(p): {q: {k: v for k, v in summ(q, sel=lambda r, p=p: r["piece"] == p).items() if k != "above"} for q in pairs} for p in (1, 0, -1, -2)},
               rows=rows)
    json.dump(out, open(os.path.join(OUT, "e35.json"), "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in out.items() if k not in ("rows", "by_group", "by_piece")}, indent=1))


def part_cross():
    """このノートの直接の解が N_max = 8 と 0.03 より大きくちがう点で、スピンが「落ちる前と後のまん中」を初めて下回る年齢を、直接の解・N8・K・Koff と、
    あれば相対論的な重力波の表で解いた N8rel(公開コードに付いてきた表のまま)について出す。結果は out/e35.json の cross。"""
    import e25_refs8 as E25
    path = os.path.join(OUT, "e35.json")
    d = json.load(open(path))
    direct = _direct()
    TG = E25.TG
    pts = {p["pid"]: p for p in points()}
    out = []
    for r in d["rows"]:
        q = r.get("direct_vs_N8")
        if q is None or q["max_tol"] <= TOL:
            continue
        pt = pts[r["pid"]]
        mid = 0.5 * (q["chi_a"] + q["chi_b"])
        cd, nv = direct[r["pid"]]
        row = dict(pid=r["pid"], group=r["group"], piece=r["piece"], alpha=r["alpha"], log10_f=r["log10_f"], M=r["M"], in_region=r["in_region"], mid=mid,
                   direct=E33.cross(TG[:nv], cd[:nv], mid), N8_T_end=r.get("N8_T_end"))
        for kd in ("N8", "K", "Koff", "N8rel"):
            w = E33.read_wm(run_dir(pt, kd))
            if w is not None:
                m = w["t"] >= T_SAVE0
                row[kd] = E33.cross(w["t"][m], w["chi"][m], mid)
        out.append(row)
        f = lambda x: "   --   " if x is None else "%.2e" % x                                       # noqa: E731
        print("pid %-9d p%2d a %.3f lf %5.2f | mid %.3f | direct %s Koff %s N8 %s K %s N8rel %s" % (r["pid"], r["piece"], r["alpha"], r["log10_f"], mid, f(row["direct"]), f(row.get("Koff")),
              f(row.get("N8")), f(row.get("K")), f(row.get("N8rel")) if "N8rel" in row else "(no run)"))
    d["cross"] = out
    json.dump(d, open(path, "w"), indent=1, default=float)


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    if part == "points":
        for p in points():
            print("%-13s pid %-9d piece %2d alpha %.4f log10 f %6.3f M %6.2f chi0 %.4f mu %.3e levels %d" % (
                p["group"], p["pid"], p["piece"], p["alpha"], np.log10(p["f"]), p["M"], p["chi0"], p["mu"], p["levels"]))
    elif part == "run":
        kind = sys.argv[2]
        nproc = int(sys.argv[3]) if len(sys.argv) > 3 else (3 if kind == "N8" else 4)
        wall = int(sys.argv[4]) if len(sys.argv) > 4 else (1500 if kind == "N8" else 600)
        only = {int(x) for x in sys.argv[5].split(",")} if len(sys.argv) > 5 else None
        part_run(kind, nproc, wall, only)
    elif part == "eval":
        part_eval()
    elif part == "cross":
        part_cross()
    else:
        raise SystemExit(__doc__)
