"""E36: 表の節を、Witte & Mummery の公開コード(Refs/code/Axion_SR)で解く試し(2026-11-30、ユーザー「Witte のコードで表を全部作り直す
ほうが修正が少なくて早いと思う」)。

表を作る仕組み(節の曲線 -> 準位 LT・戻り RZ -> 束ね -> 引き方 -> 単体版)は、節を解くコードによらない。ここでは
  - 公開コードを 1 回の起動で多くの節について続けて動かす(e36_wm_batch.jl。1 節ごとの起動とコンパイルの 20 秒をなくす)
  - 公開コードの解(年齢とスピン)を、reftab8.solve_node と同じ形の節の結果(LT・RZ・status・tau_valid)に直す
  - 表の全体から選んだ見本の節で、設定ごとの時間と、解が届く mu T を測る(本番の費用の見積もり)
を行う。公開コードのコードも率の表の値も、このリポジトリには写さない。実行の結果は Refs/code/wm_runs_e36(git に入れない)。

設定(CONFIGS): 準位の数 N_max、準位を絞るか(keep = "own": このノートの印と同じ 10・12 準位)、重力波の率(gw = nonrel: 平らな時空の式、
rel: 相対論的な表)、解く mu T の上限(tau_max。表の節は TAU_MAX = 1.3 まで解く。引き方が節の有効な年齢の 1/10 までしか使わないため)。

  python3 e36_wm_table.py same [並列]          包みの確かめ: E33 が 1 節ずつ解いた節を同じ設定で解き直して、スピンの曲線が同じかを見る
  python3 e36_wm_table.py pilot <設定> [並列] [秒] [スレッド]   見本の節を解く(1 節の上限の秒数、BLAS のスレッドの数)
  python3 e36_wm_table.py eval                 見本の結果を集める(出力 out/e36.json)
  python3 e36_wm_table.py threads              スレッド 1 本と既定の数の、解く時間と解の差(実行の記録から)
  python3 e36_wm_table.py cost [設定]          見本の時間から、表の全部の節を解く費用を見積もる(eval のあと)
"""
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out")
CODE = os.path.join(HERE, "..", "..", "Refs", "code")
RUNS = os.path.join(CODE, "wm_runs_e36")
JSON = "e36.json"                        # 出力の名前(E55 が、同じ部品を別の設定と別の出力で使う)
import e33_nmax8 as E33  # noqa: E402
import reftab8 as R  # noqa: E402

GNEW = 7484169213.942707                 # 公開コードの alpha = GNEW M mu(e32_trunc.GNEW と同じ値)
CONFIGS = {
    "K": dict(nmax=8, keep="own", gw="nonrel", tau_max=R.TAU_MAX),
    "N7": dict(nmax=7, keep=None, gw="nonrel", tau_max=R.TAU_MAX),
    "N8": dict(nmax=8, keep=None, gw="nonrel", tau_max=R.TAU_MAX),
    "N8rel": dict(nmax=8, keep=None, gw="rel", tau_max=R.TAU_MAX),
    "K013": dict(nmax=8, keep="own", gw="nonrel", tau_max=0.13),      # E33 と同じ(包みの確かめ用)
}


def node_tag(key):
    return "p%d_a%d_s%d_f%d_m%d" % tuple(key)


def node_levels(key):
    """節の印(このノートの系の分け方: 区分 1・0 の alpha 0.119--0.203 は 110、ほかは 108)。"""
    a = float(R.A_NODES[key[1]])
    return 110 if (key[0] in (1, 0) and 0.119 <= a <= 0.2035) else 108


def node_args(key, cfg, outdir):
    """公開コードの run_Nlevels.jl の引数(e32_trunc.wm_node・e33_nmax8.wm12_node と同じ並び)。"""
    a, sig, f, M, cs, chi0 = R.node_params(*key)
    mu = a / (GNEW * M)
    args = ["--MassBH", repr(float(M)), "--SpinBH", repr(float(chi0)), "--f_a", "%.6e" % f, "--alpha", repr(float(a)), "--Nmax", str(cfg["nmax"])]
    if cfg["keep"] == "own":
        lv, lst, _ = E33.KSETS["K12" if node_levels(key) == 110 else "K10"]
        args += ["--keep_levels", ",".join("-".join(x) for x in lv), "--rate_input", lst]
    if cfg["gw"] != "nonrel":
        args += ["--gw_model", cfg["gw"]]
    args += ["--tau_max", "%.6e" % (cfg["tau_max"] / mu), "--n_times", "3000", "--t_save_start", "%.3e" % (1e-13 / mu), "--analytic_jac", "--outdir", os.path.abspath(outdir)]
    return args


def run_batch(jobs, nproc, wall, threads=None, tag="batch"):
    """jobs: (出力の場所, 引数) のリスト。nproc 本の julia に分けて流す(1 本が受け持ちを順に解く)。返り値は経過時間(秒)。"""
    import e30_wm_code as W
    os.makedirs(RUNS, exist_ok=True)
    procs = []
    env = dict(os.environ, NL_MAX_WALL_SEC=str(wall))
    env.pop("WM_SRC_DIR", None)
    if threads:
        env.update(OPENBLAS_NUM_THREADS=str(threads), JULIA_NUM_THREADS=str(threads))
    t0 = time.time()
    for i in range(nproc):
        part = jobs[i::nproc]
        if not part:
            continue
        jf = os.path.join(RUNS, f"jobs_{tag}_{i}.tsv")
        with open(jf, "w") as fo:
            for d, a in part:
                fo.write("\t".join(a) + "\n")
        lf = open(os.path.join(RUNS, f"jobs_{tag}_{i}.log"), "w")
        procs.append(subprocess.Popen(["julia", "--project=" + W.ENV, os.path.join(HERE, "e36_wm_batch.jl"), jf], stdout=lf, stderr=subprocess.STDOUT, env=env))
    for p in procs:
        p.wait()
    return time.time() - t0


def read_done(d):
    f = os.path.join(d, "done.txt")
    if not os.path.exists(f):
        return None, None
    st, sec = open(f).read().split()[:2]
    return st, float(sec)


def node_record(key, d):
    """公開コードの解を、reftab8.solve_node と同じ形の節の結果に直す。解が届いた mu T までを有効とする。"""
    w = E33.read_wm(d)
    if w is None:
        return None
    a, sig, f, M, cs, chi0 = R.node_params(*key)
    mu = a / (GNEW * M)
    tau_end = float(w["t"][-1] * mu)
    nv = int(np.searchsorted(R.TAU_GRID, tau_end * 1.00001, side="right"))       # 引数の tau_max は 7 桁に丸めて渡すので、その分のゆとり
    chi = np.interp(np.log(R.TAU_GRID[:nv]), np.log(w["t"] * mu), w["chi"], left=w["chi"][0])
    with np.errstate(invalid="ignore"):
        LT, RZ, env = R.levels8(R.TAU_GRID[:nv], chi, key[0], sig, cs)
    st, sec = read_done(d)
    return dict(key=tuple(key), LT=LT.astype(np.float32), RZ=RZ.astype(np.float32), env=env, status=0 if nv == R.N_TAU else 1, tau_valid=float(R.TAU_GRID[nv - 1]) if nv else 0.0,
                tau_end=tau_end, success=w["success"], n_levels=w["n_levels"], secs=sec, state=st, chi0=chi0)


# ---------- 包みの確かめ ----------
def part_same(nproc=2):
    """E33 が 1 節ずつ(起動のたびに 1 節)解いた K10・K12 の節を、包みで続けて解き直す。スピンの曲線が同じなら、包みは公開コードの動きを変えていない。"""
    items = E33.node_items()[::6]                    # 48 節から 8 節
    cfg = CONFIGS["K013"]
    print("channels kept:", {k: E33.write_k12_list(k) for k in ("K12", "K10")})
    jobs = [(os.path.join(RUNS, "same", node_tag(key)), node_args(key, cfg, os.path.join(RUNS, "same", node_tag(key)))) for g, key, lev in items]
    dt = run_batch(jobs, nproc, 600, tag="same")
    rows = []
    for (g, key, lev), (d, _) in zip(items, jobs):
        new = E33.read_wm(d)
        old = E33.read_wm(os.path.join(CODE, E33.KSETS["K12" if node_levels(key) == 110 else "K10"][2], node_tag(key)))
        st, sec = read_done(d)
        row = dict(key=list(key), levels=node_levels(key), state=st, secs=sec)
        if new is not None and old is not None:
            n = min(len(new["t"]), len(old["t"]))
            same_grid = len(new["t"]) == len(old["t"]) and bool(np.allclose(new["t"], old["t"], rtol=1e-12))
            T = np.geomspace(max(new["t"][0], old["t"][0]), min(new["t"][-1], old["t"][-1]), 4000)
            row.update(n_new=len(new["t"]), n_old=len(old["t"]), same_grid=same_grid, t_end_new=float(new["t"][-1]), t_end_old=float(old["t"][-1]),
                       max_abs_dchi=float(np.abs(E33.at(new, T) - E33.at(old, T)).max()), success_new=new["success"], success_old=old["success"])
        rows.append(row)
        print(row, flush=True)
    out = dict(nodes=len(rows), wall_secs=dt, nproc=nproc, secs_sum=float(sum(r["secs"] or 0 for r in rows)), max_abs_dchi=float(max(r.get("max_abs_dchi", np.nan) for r in rows)), rows=rows)
    save_part("same", out)
    print({k: v for k, v in out.items() if k != "rows"})


def save_part(key, val):
    path = os.path.join(OUT, JSON)
    d = json.load(open(path)) if os.path.exists(path) else {}
    d[key] = val
    json.dump(d, open(path, "w"), indent=1, default=float)


# ---------- 見本の節 ----------
def pilot_nodes(seed=41, per_cell=2):
    """表の全体から: 区分 x alpha の帯 x f の帯ごとに per_cell 節(初期スピンの位置と M は無作為)。"""
    rng = np.random.default_rng(seed)
    a_bands = [(0.008, 0.05), (0.05, 0.119), (0.119, 0.2035), (0.2035, 0.32), (0.32, 0.5)]
    f_bands = [(8.0, 11.0), (11.25, 13.0), (13.25, 14.75), (15.0, 16.75), (17.0, 20.5)]
    allv = np.array(R.all_nodes())
    a, lf = R.A_NODES[allv[:, 1]], R.LF_NODES[allv[:, 3]]
    out = []
    for p in R.PIECES:
        for (a0, a1) in a_bands:
            for (f0, f1) in f_bands:
                idx = np.flatnonzero((allv[:, 0] == p) & (a >= a0 - 1e-9) & (a <= a1 + 1e-9) & (lf >= f0) & (lf <= f1))
                if len(idx) == 0:
                    continue
                for i in sorted(rng.choice(idx, min(per_cell, len(idx)), replace=False)):
                    out.append(tuple(int(x) for x in allv[i]))
    return sorted(set(out))


def part_pilot(name, nproc=3, wall=1500, threads=None):
    cfg = CONFIGS[name]
    keys = pilot_nodes()
    if cfg["keep"] == "own":
        print("channels kept:", {k: E33.write_k12_list(k) for k in ("K12", "K10")})
    sub = name + ("" if not threads else f"_t{threads}")
    jobs = [(os.path.join(RUNS, sub, node_tag(k)), node_args(k, cfg, os.path.join(RUNS, sub, node_tag(k)))) for k in keys]
    rng = np.random.default_rng(1)
    order = rng.permutation(len(jobs))                # 重い節を本ごとに散らす
    jobs = [jobs[i] for i in order]
    print(len(jobs), "nodes,", nproc, "julia sessions,", name, "wall", wall, "s, threads", threads, flush=True)
    dt = run_batch(jobs, nproc, wall, threads=threads, tag=sub)
    print("wall %.0f s" % dt, flush=True)


def part_eval(subs=None):
    keys = pilot_nodes()
    out = {}
    zn = np.load(os.path.join(OUT, "work", "reftab8_e32_20261130.npz"))
    for sub in sorted(os.path.basename(d) for d in glob.glob(os.path.join(RUNS, "*")) if os.path.isdir(d) and os.path.basename(d) != "same"):
        if subs is not None and sub not in subs:
            continue
        rows = []
        for k in keys:
            d = os.path.join(RUNS, sub, node_tag(k))
            st, sec = read_done(d)
            if st is None:
                continue
            rec = node_record(k, d)
            tg = R.PIECE_TAG[k[0]]
            row = dict(key=list(k), piece=k[0], alpha=float(R.A_NODES[k[1]]), log10_f=float(R.LF_NODES[k[3]]), M=float(R.M_NODES[k[4]]), state=st, secs=sec,
                       table_status=int(zn[f"status_{tg}"][k[1:]]), table_tau_valid=float(zn[f"tau_valid_{tg}"][k[1:]]))
            if rec is not None:
                row.update(status=rec["status"], tau_valid=rec["tau_valid"], tau_end=rec["tau_end"], success=rec["success"], n_levels=rec["n_levels"])
            rows.append(row)
        if not rows:
            continue
        sec = np.array([r["secs"] for r in rows])
        tv = np.array([r.get("tau_valid", 0.0) for r in rows])
        out[sub] = dict(nodes=len(rows), of=len(keys), full=int(sum(r.get("status") == 0 for r in rows)), reach_0p13=int((tv >= 0.13).sum()), reach_0p013=int((tv >= 0.013).sum()),
                        errors=int(sum(r["state"] != "ok" for r in rows)), secs_sum=float(sec.sum()), secs_median=float(np.median(sec)), secs_q90=float(np.quantile(sec, 0.9)), secs_max=float(sec.max()),
                        by_piece={str(p): dict(n=int(sum(r["piece"] == p for r in rows)), full=int(sum(r["piece"] == p and r.get("status") == 0 for r in rows)),
                                               secs_sum=float(sum(r["secs"] for r in rows if r["piece"] == p))) for p in R.PIECES},
                        not_full=[dict(key=r["key"], alpha=r["alpha"], log10_f=r["log10_f"], M=r["M"], tau_valid=r.get("tau_valid"), secs=r["secs"], table_status=r["table_status"],
                                       table_tau_valid=r["table_tau_valid"]) for r in rows if r.get("status") != 0],
                        rows=rows)
        print(sub, {k: v for k, v in out[sub].items() if k not in ("rows", "not_full")}, flush=True)
    save_part("pilot", out)


def part_cost(sub="N8_t1"):
    """見本の時間から、表の全部の節を解く費用を見積もる(eval のあと)。見本は 区分 x alpha の帯 x f の帯 の枠ごとに 2 節なので、
    枠ごとに「枠の節の数 x 見本の平均の時間」を足す。見本の時間は 1 節の上限の秒数で切れているので、上限に達した節の分は下限である。"""
    d = json.load(open(os.path.join(OUT, JSON)))
    rows = d["pilot"][sub]["rows"]
    a_bands = [(0.008, 0.05), (0.05, 0.119), (0.119, 0.2035), (0.2035, 0.32), (0.32, 0.5)]
    f_bands = [(8.0, 11.0), (11.25, 13.0), (13.25, 14.75), (15.0, 16.75), (17.0, 20.5)]
    allv = np.array(R.all_nodes())
    a, lf = R.A_NODES[allv[:, 1]], R.LF_NODES[allv[:, 3]]
    wall = max(r["secs"] for r in rows)
    cells, tot = [], dict(nodes=0, secs=0.0, not_full=0.0, at_wall=0.0, uncovered=0)
    reg = dict(nodes=0, secs=0.0, not_full=0.0, at_wall=0.0)
    for p in R.PIECES:
        for (a0, a1) in a_bands:
            for (f0, f1) in f_bands:
                n = int(((allv[:, 0] == p) & (a >= a0 - 1e-9) & (a <= a1 + 1e-9) & (lf >= f0) & (lf <= f1)).sum())
                if n == 0:
                    continue
                v = [r for r in rows if r["piece"] == p and a0 - 1e-9 <= r["alpha"] <= a1 + 1e-9 and f0 <= r["log10_f"] <= f1]
                if not v:
                    tot["uncovered"] += n
                    continue
                ms = float(np.mean([r["secs"] for r in v]))
                nf = float(np.mean([r.get("status") != 0 for r in v]))
                aw = float(np.mean([r["secs"] > 0.9 * wall for r in v]))
                cells.append(dict(piece=p, alpha=[a0, a1], log10_f=[f0, f1], nodes=n, sampled=len(v), mean_secs=ms, frac_not_full=nf, frac_at_wall=aw))
                for t in ([tot, reg] if (a0 >= 0.2 and f0 >= 15.0) else [tot]):
                    t["nodes"] += n; t["secs"] += n * ms; t["not_full"] += n * nf; t["at_wall"] += n * aw
    out = dict(config=sub, wall_secs=wall, table_nodes=int(len(allv)), covered_nodes=tot["nodes"], uncovered_nodes=tot["uncovered"], core_hours=tot["secs"] / 3600.0,
               frac_not_full=tot["not_full"] / tot["nodes"], frac_at_wall=tot["at_wall"] / tot["nodes"],
               region=dict(nodes=reg["nodes"], core_hours=reg["secs"] / 3600.0, frac_not_full=reg["not_full"] / reg["nodes"], frac_at_wall=reg["at_wall"] / reg["nodes"]),
               by_piece={str(p): dict(nodes=int(sum(c["nodes"] for c in cells if c["piece"] == p)), core_hours=float(sum(c["nodes"] * c["mean_secs"] for c in cells if c["piece"] == p) / 3600.0)) for p in R.PIECES},
               cells=cells)
    save_part("cost", out)
    print(json.dumps({k: v for k, v in out.items() if k != "cells"}, indent=1))
    for c in sorted(cells, key=lambda c: -c["nodes"] * c["mean_secs"])[:8]:
        print("  piece %2d alpha %s log f %s: %6d nodes x %6.1f s = %7.0f core-h, at wall %.2f" % (c["piece"], c["alpha"], c["log10_f"], c["nodes"], c["mean_secs"], c["nodes"] * c["mean_secs"] / 3600, c["frac_at_wall"]))


def part_threads():
    """スレッドの数の効き: 同じ点(E35 の pid 106、N_max = 8)を、既定のスレッドの数で解いた実行(Refs/code/wm_runs_pts/pid106/N8)と、
    1 本で解いた実行(同 thread_test/t1。OPENBLAS_NUM_THREADS = JULIA_NUM_THREADS = 1)の記録から、公開コードが書き出す解く時間と、解の差を読む。"""
    import re
    import e35_wm_points as E35
    pt = [p for p in E35.points() if p["pid"] == 106][0]
    out = {}
    for nm, d in (("default", E35.run_dir(pt, "N8")), ("one_thread", os.path.join(E35.RUNS, "thread_test", "t1"))):
        log = open(os.path.join(d, "run.log"), errors="replace").read()
        m = re.search(r"([0-9.]+) seconds \(.*?([0-9.]+)% compilation", log)
        out[nm] = dict(solve_secs=float(m.group(1)), compilation_percent=float(m.group(2)))
    a, b = E33.read_wm(E35.run_dir(pt, "N8")), E33.read_wm(os.path.join(E35.RUNS, "thread_test", "t1"))
    T = np.geomspace(1e5, 1.39e10, 3000)
    out["max_abs_dchi"] = float(np.abs(E33.at(a, T) - E33.at(b, T)).max())
    out["ratio"] = out["default"]["solve_secs"] / out["one_thread"]["solve_secs"]
    save_part("threads", out)
    print(out)


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    if part == "same":
        part_same(int(sys.argv[2]) if len(sys.argv) > 2 else 2)
    elif part == "pilot":
        part_pilot(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 3, int(sys.argv[4]) if len(sys.argv) > 4 else 1500, int(sys.argv[5]) if len(sys.argv) > 5 else None)
    elif part == "eval":
        part_eval()
    elif part == "threads":
        part_threads()
    elif part == "cost":
        part_cost(sys.argv[2] if len(sys.argv) > 2 else "N8_t1")
    else:
        raise SystemExit(__doc__)
