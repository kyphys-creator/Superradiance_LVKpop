"""E38: 公開コード(Witte & Mummery の Axion_SR)の解が、準位の数について収束しているかを、N_max = 8 より上で調べる(2026-11-30、
ユーザー「じゃあそれも調べよう」。E33 では N_max = 7 -> 8 で解が動く節があり、8 で足りているかは分かっていなかった)。

公開コードには、N_max = 8(n <= 8 の全部の準位 84 個と、打ち切り用の 22 個)の次に、準位を足した一覧が三つある:
  15   n = 9 の l = m の準位(911--977)と、l = m = 6・8・10 の準位を n = 15 まで足したもの(131 準位、84,028 過程)
  18   その三つの列を n = 18 まで(141 準位、84,564 過程)
  45   l = m = 6・8・10・16・20 の列を n = 45 まで(273 準位、87,072 過程)
率の表は、E30 でダウンロードした書庫(rate_sve/scattering_rates.tar.xz)に全部入っている(新しいダウンロードはない。書庫から取り出しただけ)。
n = 9 の全部の準位(l・m を尽くしたもの)の一覧は公開コードにない。ここで確かめられるのは、公開コードが足した準位の向きだけである。

重力波の過程は、N_max = 8 の表(gw_nr_rates_Nmax_8.txt)のものをそのまま使う(--gw_table_nmax 8)。足した準位には重力波の過程がつかない。
N_max = 8 との差は、足した準位の自己相互作用の過程だけの効きになる。

点は E35 の 60 点(範囲の内 32、外 28)。N_max = 7 も同じ点で解く(7 -> 8 -> 15 -> 18 -> 45 の並びを見る)。どれも 1.4e10 yr まで、
スレッド 1 本、1 回の起動で続けて解く(e36_wm_batch.jl)。N_max = 8 は E35 の実行を使う。
実行の結果は Refs/code/wm_runs_pts/pid<番号>/<名前>(git に入れない)。

  python3 e38_nmax_conv.py run <N7|N15|N18|N45> [並列] [秒] [pid,...]
  python3 e38_nmax_conv.py eval      比べる(出力 out/e38.json)
  python3 e38_nmax_conv.py levels    ちがう点で、解の中の準位を並べる(eval のあと)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out")
import e33_nmax8 as E33  # noqa: E402
import e35_wm_points as E35  # noqa: E402
import e36_wm_table as E36  # noqa: E402

CONFIGS = {"N7": dict(nmax=7, gwtab=None), "N15": dict(nmax=15, gwtab=8), "N18": dict(nmax=18, gwtab=8), "N45": dict(nmax=45, gwtab=8)}
ORDER = ["N7", "N8", "N15", "N18", "N45"]
TOL, DT_REL = 0.03, 0.02


def job(pt, name):
    cfg = CONFIGS[name]
    d = E35.run_dir(pt, name)
    args = ["--MassBH", repr(pt["M"]), "--SpinBH", repr(pt["chi0"]), "--f_a", "%.6e" % pt["f"], "--alpha", repr(pt["alpha"]), "--Nmax", str(cfg["nmax"])]
    if cfg["gwtab"]:
        args += ["--gw_table_nmax", str(cfg["gwtab"])]
    args += ["--tau_max", "%.6e" % E35.T_END, "--n_times", "3000", "--t_save_start", "%.3e" % E35.T_SAVE0, "--analytic_jac", "--outdir", os.path.abspath(d)]
    return d, args


def part_run(name, nproc=3, wall=1500, only=None):
    pts = [p for p in E35.points() if only is None or p["pid"] in only]
    jobs = [job(p, name) for p in pts]
    rng = np.random.default_rng(2)
    jobs = [jobs[i] for i in rng.permutation(len(jobs))]
    print(len(jobs), "points,", nproc, "julia sessions,", name, "wall", wall, "s", flush=True)
    dt = E36.run_batch(jobs, nproc, wall, threads=1, tag="e38_" + name)
    print("wall %.0f s" % dt, flush=True)


def part_eval():
    import kinn
    import e25_refs8 as E25
    TG = E25.TG
    lt = np.log(TG)
    inT = (TG >= 1e5) & (TG <= E35.T_END)
    rows = []
    for pt in E35.points():
        row = dict(pt, log10_f=float(np.log10(pt["f"])), in_region=bool(pt["alpha"] >= E35.R.REGION_A_MIN and pt["f"] >= 10.0 ** E35.R.REGION_LF_MIN))
        sol = {}
        for nm in ORDER:
            w = E33.read_wm(E35.run_dir(pt, nm))
            if w is None:
                continue
            sol[nm] = (E33.at(w, TG), float(w["t"][-1]))
            st, sec = E36.read_done(E35.run_dir(pt, nm))
            row[nm] = dict(T_end=float(w["t"][-1]), success=w["success"], levels=w["n_levels"], secs=sec, chi_end=float(w["chi"][-1]))
        for a, b in (("N7", "N8"), ("N8", "N15"), ("N15", "N18"), ("N18", "N45"), ("N8", "N45")):
            if a in sol and b in sol:
                end = min(sol[a][1], sol[b][1])
                n = int(np.searchsorted(TG, end * 1.0000001, side="right"))
                if n < 2:
                    continue
                d = kinn._tol_dist(TG[:n], sol[a][0][:n], sol[b][0][:n], DT_REL)
                m = inT[:n].copy()
                if n < len(TG):
                    m &= lt[:n] <= lt[n - 1] - np.log1p(DT_REL)
                if not m.any():
                    continue
                k = int(np.flatnonzero(m)[np.argmax(d[m])])
                row[f"{a}_vs_{b}"] = dict(max_tol=float(d[m].max()), ages_above=int((d[m] > TOL).sum()), ages=int(m.sum()), T_at_max=float(TG[k]), chi_a=float(sol[a][0][k]), chi_b=float(sol[b][0][k]),
                                          full=bool(end >= E35.T_END * 0.98))
        rows.append(row)
        f = lambda q: "-" if q not in row else "%.3f%s" % (row[q]["max_tol"], "" if row[q]["full"] else "*")   # noqa: E731
        print("%-13s pid %-9d p%2d a %.3f lf %5.2f | 7-8 %s | 8-15 %s | 15-18 %s | 18-45 %s | 8-45 %s" % (row["group"], row["pid"], row["piece"], row["alpha"], row["log10_f"],
              f("N7_vs_N8"), f("N8_vs_N15"), f("N15_vs_N18"), f("N18_vs_N45"), f("N8_vs_N45")), flush=True)

    def summ(q, sel=lambda r: True):
        v = [r for r in rows if sel(r) and q in r]
        y = np.array([r[q]["max_tol"] for r in v])
        return dict(n=len(v), full=int(sum(r[q]["full"] for r in v)), within_0p01=int((y <= 0.01).sum()), within_0p03=int((y <= TOL).sum()), above_0p03=int((y > TOL).sum()),
                    max=float(y.max()) if len(y) else None,
                    above=[dict(pid=r["pid"], group=r["group"], piece=r["piece"], alpha=r["alpha"], log10_f=r["log10_f"], M=r["M"], **r[q]) for r in v if r[q]["max_tol"] > TOL])
    pairs = ["N7_vs_N8", "N8_vs_N15", "N15_vs_N18", "N18_vs_N45", "N8_vs_N45"]
    out = dict(n_points=len(rows), runs={nm: dict(done=int(sum(nm in r for r in rows)), reached_end=int(sum(r.get(nm, {}).get("T_end", 0) >= E35.T_END * 0.999 for r in rows)),
                                                   secs_median=float(np.median([r[nm]["secs"] for r in rows if nm in r and r[nm]["secs"]])) if any(nm in r and r[nm]["secs"] for r in rows) else None,
                                                   secs_sum=float(sum(r[nm]["secs"] or 0 for r in rows if nm in r)), levels=sorted({r[nm]["levels"] for r in rows if nm in r})) for nm in ORDER},
               all={q: summ(q) for q in pairs},
               in_region={q: {k: v for k, v in summ(q, lambda r: r["in_region"]).items() if k != "above"} for q in pairs},
               outside_region={q: {k: v for k, v in summ(q, lambda r: not r["in_region"]).items() if k != "above"} for q in pairs}, rows=rows)
    json.dump(out, open(os.path.join(OUT, "e38.json"), "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


def part_levels():
    """N_max = 8 と「15」の解が 0.03 より大きくちがう点で、それぞれの解の中で大きく育った準位と、「15」にだけある準位の占有の最大を並べる。
    足した準位に重力波の過程がつかないこと(--gw_table_nmax 8)の効きを見る。結果は out/e38.json の levels。"""
    import e39_level_growth as G
    path = os.path.join(OUT, "e38.json")
    d = json.load(open(path))
    pts = {p["pid"]: p for p in E35.points()}
    out = []
    for r in d["rows"]:
        q = r.get("N8_vs_N15")
        if q is None or q["max_tol"] <= TOL:
            continue
        pt = pts[r["pid"]]
        r8, r15 = G.read_run(E35.run_dir(pt, "N8")), G.read_run(E35.run_dir(pt, "N15"))
        row = dict(pid=r["pid"], piece=r["piece"], alpha=r["alpha"], log10_f=r["log10_f"], N8_vs_N15=q["max_tol"])
        for nm, rr in (("N8", r8), ("N15", r15)):
            mx = rr["u"].max(axis=1)
            o = np.argsort(-mx)[:6]
            m = rr["t"] >= 1e3
            row[nm] = dict(top=[dict(level=G.label(rr["modes"][i]), u_max=float(mx[i]), t_max=float(rr["t"][int(np.argmax(rr["u"][i]))])) for i in o],
                           chi_1e6=float(np.interp(1e6, rr["t"][m], rr["chi"][m])), chi_1e8=float(np.interp(1e8, rr["t"][m], rr["chi"][m])), chi_1e10=float(np.interp(1e10, rr["t"][m], rr["chi"][m])))
        row["only_in_N15"] = sorted([dict(level=G.label(mm), u_max=float(r15["u"][i].max())) for i, mm in enumerate(r15["modes"]) if mm not in r8["modes"] and r15["u"][i].max() > 1e-20],
                                    key=lambda x: -x["u_max"])
        out.append(row)
        print("pid %-9d a %.3f lf %5.2f | N8 top: %s | N15 top: %s | only in N15: %s" % (r["pid"], r["alpha"], r["log10_f"], " ".join("%s %.0e" % (x["level"], x["u_max"]) for x in row["N8"]["top"][:4]),
              " ".join("%s %.0e" % (x["level"], x["u_max"]) for x in row["N15"]["top"][:5]), " ".join("%s %.0e" % (x["level"], x["u_max"]) for x in row["only_in_N15"][:3])))
    d["levels"] = out
    json.dump(d, open(path, "w"), indent=1, default=float)


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    if part == "run":
        only = {int(x) for x in sys.argv[5].split(",")} if len(sys.argv) > 5 else None
        part_run(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 3, int(sys.argv[4]) if len(sys.argv) > 4 else 1500, only)
    elif part == "eval":
        part_eval()
    elif part == "levels":
        part_levels()
    else:
        raise SystemExit(__doc__)
