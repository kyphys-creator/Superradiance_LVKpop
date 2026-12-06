"""E55: 表の作り直しの見本。E36 の見本 170 節を、D23 の設定(E51 の一式: N_max = 8 の 106 準位 + 911–977、Teukolsky の重力波、
直した超放射の表)で公開コードに解かせて、時間と、解が届く mu T を測る(ユーザー「n=9 で止めて表の作り直しに進む」、2026-12-04)。

E36 の見本は、N_max = 8・平らな時空の重力波だった。部品(節の引数、束ねて流す包み、節の結果への直し、費用の数え方)は E36 のものを使い、
設定と入力の場所だけを変える。
  pilot [並列] [秒]  : 見本の 170 節を解く(スレッド 1 本。結果は Refs/code/wm_runs_e36/N9lm_t1。済んだ節は飛ばす)
  eval               : 結果を集める(E36 の見本(N8_t1)と節ごとに比べる)
  cost               : 表の全部の節を解く費用の見積もり(枠ごとに、節の数 x 見本の平均の時間)
  h2 <フォルダ>      : Hoffman2 で解いた見本(wmtab.py。持ち帰った結果と log/)を、Mac Studio の見本と節ごとに比べる
  env <versions.txt> : Hoffman2 の Julia の環境の版を、Mac Studio の Manifest と比べる
実行: research/calc から。出力: out/e55.json。公開コードの表・一覧の中身はリポジトリに写さない。
"""
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out")
import e36_wm_table as E36  # noqa: E402
import e51_n9_resolve as E51  # noqa: E402
import reftab8 as R  # noqa: E402

SUB = "N9lm_t1"
CFG = dict(nmax=9, keep=None, gw="rel", tau_max=R.TAU_MAX)
E36.JSON = "e55.json"


def node_args(key, outdir):
    return E36.node_args(key, CFG, outdir) + ["--rate_input", os.path.join(E51.N9SRC, "rate_sve", E51.RIN), "--gw_table_nmax", "9lm"]


def part_pilot(nproc=6, wall=900):
    import e30_wm_code as W
    keys = E36.pilot_nodes()
    jobs = [node_args(k, os.path.join(E36.RUNS, SUB, E36.node_tag(k))) for k in keys]
    jobs = [jobs[i] for i in np.random.default_rng(1).permutation(len(jobs))]          # E36 と同じ並べ替え(重い節を本ごとに散らす)
    env = dict(os.environ, NL_MAX_WALL_SEC=str(wall), WM_SRC_DIR=E51.N9SRC, NL_GW_KERR_DIR=E51.KDIR, OPENBLAS_NUM_THREADS="1", JULIA_NUM_THREADS="1")
    print(len(jobs), "nodes,", nproc, "julia sessions, wall", wall, "s, source", E51.N9SRC, flush=True)
    t0, procs = time.time(), []
    for i in range(nproc):
        jf = os.path.join(E36.RUNS, "jobs_%s_%d.tsv" % (SUB, i))
        open(jf, "w").write("".join("\t".join(a) + "\n" for a in jobs[i::nproc]))
        lf = open(os.path.join(E36.RUNS, "jobs_%s_%d.log" % (SUB, i)), "w")
        procs.append(subprocess.Popen(["julia", "--project=" + W.ENV, os.path.join(HERE, "e36_wm_batch.jl"), jf], stdout=lf, stderr=subprocess.STDOUT, env=env))
    for p in procs:
        p.wait()
    print("wall %.0f s" % (time.time() - t0), flush=True)


def part_eval():
    E36.part_eval(subs=(SUB, "N8_t1"))
    d = json.load(open(os.path.join(OUT, "e55.json")))["pilot"]
    a = {tuple(r["key"]): r for r in d[SUB]["rows"]}
    b = {tuple(r["key"]): r for r in d["N8_t1"]["rows"]}
    both = sorted(set(a) & set(b))
    ra, rb = np.array([a[k]["secs"] for k in both]), np.array([b[k]["secs"] for k in both])
    fa, fb = np.array([a[k].get("status") == 0 for k in both]), np.array([b[k].get("status") == 0 for k in both])
    out = dict(nodes=len(both), secs_sum=[float(ra.sum()), float(rb.sum())], secs_median=[float(np.median(ra)), float(np.median(rb))], ratio_median=float(np.median(ra / rb)),
               full=[int(fa.sum()), int(fb.sum())], full_both=int((fa & fb).sum()), full_only_new=int((fa & ~fb).sum()), full_only_old=int((~fa & fb).sum()),
               levels=sorted({a[k].get("n_levels") for k in both if a[k].get("n_levels") is not None}))
    E36.save_part("vs_N8", out)
    print(json.dumps(out, indent=1))


def part_h2(out):
    """Hoffman2 で解いた見本(wmtab.py、h2/wm_array.sh)を、Mac Studio の見本(part_pilot)と比べる。 out: 持ち帰った結果のフォルダ(log/ にジョブの記録)"""
    import glob, re
    import wmtab
    d = wmtab.part_same(out)
    rows = d.pop("rows")
    host = {}
    for f in glob.glob(os.path.join(out, "build8_[0-9]*.npz")):
        for k in R._unpack(f):
            host[tuple(k)] = str(R._read_npz(f)["host"])
    cpu, tasks = {}, []
    for f in sorted(glob.glob(os.path.join(out, "log", "*.out"))):
        t = open(f).read()
        m = re.search(r"=== buildwm (\d+)/\d+ job \S+ on (\S+) \((.*?)\) julia", t)
        e = re.search(r"saved (\d+)/(\d+) nodes, (\d+) not solved, (\d+) s", t)
        pk = re.search(r"peak memory \(cgroup\): (\d+)", t)
        if not (m and e):
            continue
        cpu[m.group(2)] = m.group(3)
        tid = int(m.group(1))
        keys = [tuple(x["key"]) for x in rows if host[tuple(x["key"])] == m.group(2)]
        tasks.append(dict(task=tid, host=m.group(2), nodes=int(e.group(2)), unsolved=int(e.group(3)), wall_s=int(e.group(4)), peak_GB=round(int(pk.group(1)) / 1e9, 2) if pk else None))
    full = [x for x in rows if x["status"] == [0, 0]]
    dl = np.array([x["max_dLT"] for x in full])
    by_cpu = {}
    for x in rows:
        if x["secs"][1] > 0 and x["status"] == [0, 0]:
            by_cpu.setdefault(cpu.get(host[tuple(x["key"])], "?"), []).append(x["secs"][0] / x["secs"][1])
    n_wall = [int(sum(x["status"][i] == 1 for x in rows)) for i in (0, 1)]
    d.update(n_full=[int(sum(x["status"][i] == 0 for x in rows)) for i in (0, 1)], n_wall=n_wall, n_error=[int(sum(x["status"][i] == 2 for x in rows)) for i in (0, 1)],
             status_changed=[dict(key=x["key"], status=x["status"], tau_valid=x["tau_valid"], secs=x["secs"], host=host[tuple(x["key"])]) for x in rows if x["status"][0] != x["status"][1]],
             dLT_full=dict(n_zero=int((dl == 0).sum()), n_le_1e3=int((dl <= 1e-3).sum()), n_gt_1e2=int((dl > 1e-2).sum()), max=float(dl.max()),
                           worst=sorted([dict(key=x["key"], max_dLT=x["max_dLT"], max_dRZ=x["max_dRZ"]) for x in full], key=lambda y: -y["max_dLT"])[:5]),
             wall_tau_valid=[dict(key=x["key"], tau_valid=x["tau_valid"]) for x in rows if x["status"] == [1, 1]],
             secs_ratio_by_cpu={c: dict(n=len(v), median=float(np.median(v)), min=float(min(v)), max=float(max(v))) for c, v in by_cpu.items()},
             secs_full=dict(h2_median=float(np.median([x["secs"][0] for x in full])), mac_median=float(np.median([x["secs"][1] for x in full])),
                            h2_sum=float(sum(x["secs"][0] for x in full)), mac_sum=float(sum(x["secs"][1] for x in full))),
             tasks=tasks, task_wall_sum_h=sum(t["wall_s"] for t in tasks) / 3600.0, peak_GB_max=max([t["peak_GB"] or 0 for t in tasks], default=None),
             overhead_s_median=float(np.median([t["wall_s"] - sum(x["secs"][0] for x in rows if 0) for t in tasks])) if 0 else None)
    d.pop("overhead_s_median")
    E36.save_part("h2", d)
    print(json.dumps({k: v for k, v in d.items() if k not in ("tasks", "wall_tau_valid")}, indent=1, ensure_ascii=False))


def part_env(vfile):
    """Hoffman2 の Julia の環境($HOME/wm/env611、h2/julia_env.sh が versions.txt に書く)の版を、Mac Studio の Refs/code/wm_env の Manifest と比べる。"""
    import tomllib
    m = tomllib.load(open(os.path.join(HERE, "..", "..", "Refs", "code", "wm_env", "Manifest.toml"), "rb"))
    mac = {k: v[0]["version"].split("+")[0] for k, v in m["deps"].items() if "git-tree-sha1" in v[0]}
    h2 = {ln.split()[0]: ln.split()[1].split("+")[0] for ln in open(vfile)}
    diff = {k: [mac[k], h2.get(k)] for k in sorted(mac) if h2.get(k) != mac[k]}
    d = dict(mac_julia=m["julia_version"], mac_packages=len(mac), same=len(mac) - len(diff), different=diff,
             solver={k: mac[k] for k in ("OrdinaryDiffEq", "OrdinaryDiffEqFIRK", "DifferentialEquations", "LinearSolve", "SciMLBase")})
    E36.save_part("env", d)
    print(json.dumps(d, indent=1))


if __name__ == "__main__":
    a = sys.argv[2:]
    if sys.argv[1] == "pilot":
        part_pilot(int(a[0]) if a else 6, int(a[1]) if len(a) > 1 else 900)
    elif sys.argv[1] == "eval":
        part_eval()
    elif sys.argv[1] == "h2":
        part_h2(a[0])
    elif sys.argv[1] == "env":
        part_env(a[0])
    elif sys.argv[1] == "cost":
        E36.part_cost(SUB)
