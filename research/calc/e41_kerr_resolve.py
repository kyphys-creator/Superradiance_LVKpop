"""E41: E35 の 60 点を、そろえた Teukolsky の表で解き直す(2026-11-30。E40 で合意した手順の 1 番目)。

公開コード(Witte & Mummery の Axion_SR)の --gw_model rel は、Teukolsky の表がある対だけ重力波の率を掛け替える。付いてきた表だけだと、
表のある対とない対がまざって、育つ準位が入れ替わる点があった(E40)。ここでは、l = m <= 4 の列(n <= 8)の準位から 211・322・433・544 への
遷移と、同じ列の中の遷移の表を作り足した一式で、N_max = 8 の解を作り直す。

  freeze   使う表の一式を別の場所に固める(Refs/code/gw_kerr_n8。付いてきた 409 表と、作り足した表のうち両方の準位が n <= 8 で 372 点
           そろったもの)。表づくり(n = 9--12 の分)が同じ場所で続いていても、解に使う表が途中で変わらないようにするため
  run [並列] [秒] [pid,...]   60 点を解く(--gw_model rel、環境変数 NL_GW_KERR_DIR で固めた一式を指す。1.4e10 yr まで、スレッド 1 本)
  eval     平らな時空の式の解(E35 の N8)・付いてきた表だけの解(N8rel、3 点)と比べる(出力 out/e41.json)
実行の結果は Refs/code/wm_runs_pts/pid<番号>/N8kerr(git に入れない)。公開コードのコードも表の値も、このリポジトリには写さない。
"""
import collections
import json
import os
import re
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out")
import e33_nmax8 as E33  # noqa: E402
import e35_wm_points as E35  # noqa: E402
import e36_wm_table as E36  # noqa: E402
import e40_kerr_tables as E40  # noqa: E402

KIND = "N8kerr"
KDIR = os.path.abspath(os.path.join(HERE, "..", "..", "Refs", "code", "gw_kerr_n8"))
FULL = 372
TOL, DT_REL = 0.03, 0.02
AGES = [1e6, 1e7, 1e8, 1e9, 1e10]


def save_part(key, val):
    path = os.path.join(OUT, "e41.json")
    d = json.load(open(path)) if os.path.exists(path) else {}
    d[key] = val
    json.dump(d, open(path, "w"), indent=1, default=float)


def part_freeze():
    T0, T1 = E40.tables(E40.ORIG), E40.tables(E40.EXT)
    os.makedirs(KDIR, exist_ok=True)
    new, skipped = [], []
    for k, p in sorted(T1.items()):
        if k in T0:
            continue
        rows, _ = E40.read(p)
        if max(k[1][0], k[2][0]) > 8:
            continue
        (new if len(rows) >= FULL else skipped).append(k)
    for k in list(T0) + new:
        src = (T0 if k in T0 else T1)[k]
        shutil.copy2(src, os.path.join(KDIR, os.path.basename(src)))
    nd = E40.needed()
    have = set(T0) | set(new)
    has = lambda a, b: ("tr", a, b) in have or ("tr", b, a) in have                                    # noqa: E731
    out = dict(original=len(T0), added=len(new), not_complete=[E40.lab(k[1]) + ">" + E40.lab(k[2]) for k in skipped], files=len([f for f in os.listdir(KDIR) if f.endswith(".dat")]),
               still_missing={nm: [E40.lab(a) + ">" + E40.lab(b) for a, b in prs if not has(a, b)] for nm, prs in nd.items() if nm in ("p1", "p2")},
               added_list=sorted(E40.lab(k[1]) + ">" + E40.lab(k[2]) for k in new))
    save_part("freeze", out)
    print(json.dumps({k: v for k, v in out.items() if k != "added_list"}, indent=1))


def job(pt):
    d = E35.run_dir(pt, KIND)
    args = ["--MassBH", repr(pt["M"]), "--SpinBH", repr(pt["chi0"]), "--f_a", "%.6e" % pt["f"], "--alpha", repr(pt["alpha"]), "--Nmax", "8", "--gw_model", "rel",
            "--tau_max", "%.6e" % E35.T_END, "--n_times", "3000", "--t_save_start", "%.3e" % E35.T_SAVE0, "--analytic_jac", "--outdir", os.path.abspath(d)]
    return d, args


def part_run(nproc=3, wall=1500, only=None):
    assert os.path.isdir(KDIR), "run freeze first"
    pts = [p for p in E35.points() if only is None or p["pid"] in only]
    jobs = [job(p) for p in pts]
    rng = np.random.default_rng(3)
    jobs = [jobs[i] for i in rng.permutation(len(jobs))]
    os.environ["NL_GW_KERR_DIR"] = KDIR
    print(len(jobs), "points,", nproc, "julia sessions, wall", wall, "s, tables", KDIR, flush=True)
    dt = E36.run_batch(jobs, nproc, wall, threads=1, tag="e41_" + KIND)
    print("wall %.0f s" % dt, flush=True)


def kerr_channels(d):
    """実行の記録から、Teukolsky の表がついた過程の数(消滅 a/b、遷移 c/d)と、Kerr 時空の厳密な振動数を使う準位の数(e/f)。"""
    f = os.path.join(d, "run.log")
    if not os.path.exists(f):
        return None
    m = re.search(r"Teukolsky tables for (\d+)/(\d+) annihilation and (\d+)/(\d+) transition.*?Leaver frequencies for (\d+)/(\d+) levels", open(f, errors="replace").read())
    return [int(x) for x in m.groups()] if m else None


def part_eval():
    import kinn
    import e25_refs8 as E25
    import e39_level_growth as G
    TG = E25.TG
    lt = np.log(TG)
    inT = (TG >= 1e5) & (TG <= E35.T_END)
    rows = []
    direct = E35._direct()                                   # このノートの新しい運動論の直接の解(E34)。pid -> (TG の上のスピン, 有効な点の数)
    for pt in E35.points():
        row = dict(pid=pt["pid"], group=pt["group"], piece=pt["piece"], alpha=pt["alpha"], log10_f=float(np.log10(pt["f"])), M=pt["M"],
                   in_region=bool(pt["alpha"] >= E35.R.REGION_A_MIN and pt["f"] >= 10.0 ** E35.R.REGION_LF_MIN))
        sol = {}
        for nm in ("N8", KIND, "N8rel"):
            d = E35.run_dir(pt, nm)
            w = E33.read_wm(d)
            if w is None:
                continue
            sol[nm] = (E33.at(w, TG), float(w["t"][-1]), w)
            st, sec = E36.read_done(d)
            rr = G.read_run(d)
            top = sorted(((float(rr["u"][i].max()), k) for i, k in enumerate(rr["modes"])), reverse=True)[:6]
            lad3 = {G.label(k): float(rr["u"][i].max()) for i, k in enumerate(rr["modes"]) if k[1] == k[2] == 3}
            row[nm] = dict(T_end=float(w["t"][-1]), success=w["success"], secs=sec, ladder3=lad3, chi=[float(np.interp(np.log(a), np.log(w["t"]), w["chi"])) if a <= w["t"][-1] else None for a in AGES],
                           top=[dict(level=G.label(k), u_max=u) for u, k in top], kerr_channels=kerr_channels(d))
        if pt["pid"] in direct:
            cd, nv = direct[pt["pid"]]
            if nv >= 2:
                sol["direct"] = (np.concatenate([cd[:nv], np.full(len(TG) - nv, cd[nv - 1])]), float(TG[nv - 1]), dict(t=TG[:nv], chi=cd[:nv]))
        for a, b in (("N8", KIND), ("N8rel", KIND), ("direct", KIND), ("direct", "N8")):
            if a in sol and b in sol:
                end = min(sol[a][1], sol[b][1])
                n = int(np.searchsorted(TG, end * 1.0000001, side="right"))
                if n < 2:
                    continue
                dd = kinn._tol_dist(TG[:n], sol[a][0][:n], sol[b][0][:n], DT_REL)
                m = inT[:n].copy()
                if n < len(TG):
                    m &= lt[:n] <= lt[n - 1] - np.log1p(DT_REL)
                if not m.any():
                    continue
                k = int(np.flatnonzero(m)[np.argmax(dd[m])])
                q = dict(max_tol=float(dd[m].max()), T_at_max=float(TG[k]), chi_a=float(sol[a][0][k]), chi_b=float(sol[b][0][k]), full=bool(end >= E35.T_END * 0.98))
                if q["max_tol"] > TOL:                                # スピンが「二つの解のまん中」を初めて下回る年齢
                    mid = 0.5 * (q["chi_a"] + q["chi_b"])
                    q["mid"] = mid
                    for nm in sorted({a, b} | ({"direct", "N8rel"} & set(sol))):
                        w = sol[nm][2]
                        mm = w["t"] >= E35.T_SAVE0
                        q["cross_" + nm] = E33.cross(w["t"][mm], w["chi"][mm], mid)
                row[f"{a}_vs_{b}"] = q
        rows.append(row)
        q = row.get(f"N8_vs_{KIND}")
        print("%-13s pid %-9d p%2d a %.3f lf %5.2f | N8 vs %s: %s | top %s | channels %s" % (
            row["group"], row["pid"], row["piece"], row["alpha"], row["log10_f"], KIND, "-" if q is None else "%.3f%s" % (q["max_tol"], "" if q["full"] else "*"),
            " ".join(x["level"] for x in row.get(KIND, {}).get("top", [])[:4]), row.get(KIND, {}).get("kerr_channels")), flush=True)

    def summ(sel, key=f"N8_vs_{KIND}"):
        v = [r for r in rows if sel(r) and key in r]
        y = np.array([r[key]["max_tol"] for r in v])
        return dict(n=len(v), full=int(sum(r[key]["full"] for r in v)), within_0p01=int((y <= 0.01).sum()), within_0p03=int((y <= TOL).sum()), above_0p03=int((y > TOL).sum()),
                    max=float(y.max()) if len(y) else None)
    done = [r for r in rows if KIND in r]
    out = dict(points=len(rows), solved=len(done), reached_end=int(sum(r[KIND]["T_end"] >= E35.T_END * 0.999 for r in done)),
               secs_median=float(np.median([r[KIND]["secs"] for r in done if r[KIND]["secs"]])) if done else None, secs_sum=float(sum(r[KIND]["secs"] or 0 for r in done)),
               kerr_channels=dict(collections.Counter(str(r[KIND]["kerr_channels"]) for r in done)),
               in_region=summ(lambda r: r["in_region"]), outside_region=summ(lambda r: not r["in_region"]),
               direct_vs_kerr=dict(in_region=summ(lambda r: r["in_region"], f"direct_vs_{KIND}"), outside_region=summ(lambda r: not r["in_region"], f"direct_vs_{KIND}")),
               direct_vs_flat=dict(in_region=summ(lambda r: r["in_region"], "direct_vs_N8"), outside_region=summ(lambda r: not r["in_region"], "direct_vs_N8")), rows=rows)
    save_part("eval", out)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    if part == "freeze":
        part_freeze()
    elif part == "run":
        only = {int(x) for x in sys.argv[4].split(",")} if len(sys.argv) > 4 else None
        part_run(int(sys.argv[2]) if len(sys.argv) > 2 else 3, int(sys.argv[3]) if len(sys.argv) > 3 else 1500, only)
    elif part == "eval":
        part_eval()
    else:
        raise SystemExit(__doc__)
