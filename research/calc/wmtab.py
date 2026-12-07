"""表の節を、Witte & Mummery の公開コードで解く本番の部品(D23 の設定: N_max = 8 の 106 準位 + 911–977、Teukolsky の重力波、
直した超放射の表。研究ノート E51・E55。ユーザー「n=9 で止めて表の作り直しに進む」「表の全部」、2026-12-04)。

reftab8.build_task(自前の運動論)と同じ形の結果のファイル(<out>/build8_<番号>.npz)を作るので、束ねるのは reftab8.py merge のままでよい。
公開コードのコードも表の値も、このリポジトリには写さない(実行のときに読む。e36_wm_batch.jl)。

  python3 wmtab.py plan <out> [pilot]        解く節の一覧 <out>/build8_nodes.npy を作る(pilot なら E36 の見本の 170 節だけ)
  python3 wmtab.py task <番号> <本数> <out>   1 本: 受け持ちの節を解く(Hoffman2 では h2/run.py buildwm から呼ぶ)
  python3 wmtab.py same <out>                確かめ: <out> の結果を、E55 の見本(Refs/code/wm_runs_e36/N9lm_t1)から E36 の部品で作った節の結果と比べる

1 本の動き: 受け持ちの節を WMTAB_NPROC 本の julia に分けて続けて解かせ、節が終わるたびに、公開コードの出力(年齢とスピン)を節の結果
(準位 LT・戻り RZ・status・tau_valid)に直して、出力を消す(1 節の出力は約 15 MB。残すと表の全部で 5 TB になる)。every 節か every_s 秒
ごとに保存し直す。保存したものがあれば続きから解く。終了の合図(SIGTERM)を受けたら、julia を止めて、その場で保存してやめる。

場所は環境変数で渡す(既定は Mac Studio の場所):
  WMTAB_SRC   公開コードの src の写し(E51 の wm_n9/src)        WMTAB_KDIR  Teukolsky の表のフォルダ(E51 の gw_kerr_n9)
  WMTAB_ENV   julia の環境(Project.toml のある場所)             WMTAB_RAW   出力を一時的に置く場所(既定は $TMPDIR か <out>/raw)
  WMTAB_WALL  1 節の時間の上限(秒、既定 900)                    WMTAB_NPROC 並列の本数(既定は SLURM_CPUS_PER_TASK か 1)
節の印(levels)は 113(準位の数)。
"""
import glob
import hashlib
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import reftab8 as R  # noqa: E402

CODE = os.path.join(HERE, "..", "..", "Refs", "code")
SRC = os.environ.get("WMTAB_SRC", os.path.join(CODE, "wm_n9", "src"))
KDIR = os.environ.get("WMTAB_KDIR", os.path.join(CODE, "gw_kerr_n9"))
ENV = os.environ.get("WMTAB_ENV", os.path.join(CODE, "wm_env"))
RIN = "load_rate_input_n8p7.txt"
GWTAG = "9lm"
LEVELS = 113
GNEW = 7484169213.942707                 # 公開コードの alpha = GNEW M mu(e36_wm_table.GNEW と同じ値)


def node_tag(key):
    return "p%d_a%d_s%d_f%d_m%d" % tuple(key)


def node_args(key, outdir):
    """公開コードの run_Nlevels.jl の引数(e55_table_pilot.node_args と同じ並び)。"""
    a, sig, f, M, cs, chi0 = R.node_params(*key)
    mu = a / (GNEW * M)
    return ["--MassBH", repr(float(M)), "--SpinBH", repr(float(chi0)), "--f_a", "%.6e" % f, "--alpha", repr(float(a)), "--Nmax", "9", "--gw_model", "rel",
            "--tau_max", "%.6e" % (R.TAU_MAX / mu), "--n_times", "3000", "--t_save_start", "%.3e" % (1e-13 / mu), "--analytic_jac", "--outdir", os.path.abspath(outdir),
            "--rate_input", os.path.join(SRC, "rate_sve", RIN), "--gw_table_nmax", GWTAG]


def read_run(d):
    """公開コードの出力: 年齢(yr)、スピン、終わり方(e33_nmax8.read_wm と同じ読み方)。"""
    fs = glob.glob(os.path.join(d, "Spin_*.dat"))
    if not fs:
        return None
    bn = os.path.basename(fs[0])[5:]
    t, a = np.loadtxt(os.path.join(d, "Time_" + bn)), np.loadtxt(os.path.join(d, "Spin_" + bn))
    log = open(os.path.join(d, "run.log"), errors="replace").read()
    ret = [ln for ln in log.splitlines() if "solver retcode" in ln]
    ok = t > 0
    return dict(t=t[ok], chi=a[ok], success=bool(ret and "Success" in ret[-1]))


def node_record(key, d):
    """節の結果(e36_wm_table.node_record と同じ決め方。解が届いた mu T までを有効とする)。出力が読めなければ失敗(status 2)。"""
    a, sig, f, M, cs, chi0 = R.node_params(*key)
    mu = a / (GNEW * M)
    st, sec = "missing", 0.0
    if os.path.exists(os.path.join(d, "done.txt")):
        w = open(os.path.join(d, "done.txt")).read().split()
        st, sec = w[0], float(w[1])
    try:
        w = read_run(d)
        if w is None or len(w["t"]) < 2:
            raise ValueError("no output")
        tau_end = float(w["t"][-1] * mu)
        nv = int(np.searchsorted(R.TAU_GRID, tau_end * 1.00001, side="right"))
        chi = np.interp(np.log(R.TAU_GRID[:nv]), np.log(w["t"] * mu), w["chi"], left=w["chi"][0])
        with np.errstate(invalid="ignore"):
            LT, RZ, env = R.levels8(R.TAU_GRID[:nv], chi, key[0], sig, cs)
        full = nv == R.N_TAU
        return dict(key=tuple(key), LT=LT.astype(np.float32), RZ=RZ.astype(np.float32), env=env, status=0 if full else 1, tau_valid=float(R.TAU_GRID[nv - 1]) if nv else 0.0,
                    reason="ok" if full else ("wall" if st == "ok" else st)[:200], chi0=chi0, secs=sec, levels=LEVELS)
    except Exception as e:                       # noqa: BLE001(どの例外でも、その節だけ失敗にする)
        return dict(key=tuple(key), LT=np.full(len(R.P8), np.nan, np.float32), RZ=np.full(len(R.G_LT), np.nan, np.float32), env=0.0, status=2, tau_valid=0.0,
                    reason=("error: %s %r" % (st, e))[:200], chi0=chi0, secs=sec, levels=LEVELS)


def code_hashes():
    """節を解いた入力の sha256(先頭 16 字): この部品、包み、公開コードの解き手、過程の一覧、重力波の一覧。"""
    fs = {"wmtab.py": os.path.join(HERE, "wmtab.py"), "e36_wm_batch.jl": os.path.join(HERE, "e36_wm_batch.jl"), "reftab8.py": os.path.join(HERE, "reftab8.py"),
          "run_Nlevels.jl": os.path.join(SRC, "Nlevels_Runs", "run_Nlevels.jl"), "solve_system_unified.jl": os.path.join(SRC, "solve_system_unified.jl"),
          "load_rates.jl": os.path.join(SRC, "load_rates.jl"), RIN: os.path.join(SRC, "rate_sve", RIN),
          "gw_nr_rates_Nmax_%s.txt" % GWTAG: os.path.join(SRC, "rate_sve", "gw_nr_rates_Nmax_%s.txt" % GWTAG)}
    out = {k: hashlib.sha256(open(p, "rb").read()).hexdigest()[:16] for k, p in fs.items()}
    out["kerr_tables"] = len([f for f in os.listdir(KDIR) if f.endswith(".dat")])
    return out


def _pack(res, wall):
    """reftab8._pack と同じ名前の配列(reftab8._unpack と merge_build がそのまま読める)。cap は 1 節の時間の上限(秒)。"""
    z2 = np.zeros((len(res), 2), np.int64)
    return dict(levels_node=np.array([r["levels"] for r in res], np.int8), levels=LEVELS, code=json.dumps(code_hashes()), key=np.array([r["key"] for r in res], int).reshape(-1, 5),
                LT=np.array([r["LT"] for r in res], np.float32).reshape(len(res), len(R.P8)), RZ=np.array([r["RZ"] for r in res], np.float32).reshape(len(res), len(R.G_LT)),
                env=np.array([r["env"] for r in res]), status=np.array([r["status"] for r in res], np.int8), tau_valid=np.array([r["tau_valid"] for r in res]),
                secs=np.array([r["secs"] for r in res]), nfev=z2, njump=z2, nbh=z2, reason=np.array([r["reason"] for r in res]), chi0=np.array([r["chi0"] for r in res]),
                cap=int(wall), host=platform.node(), solver="Axion_SR run_Nlevels.jl (julia %s)" % os.environ.get("WMTAB_JULIA_VERSION", "?"))


def plan(out, pilot=False):
    os.makedirs(out, exist_ok=True)
    if pilot:
        import e36_wm_table as E36
        todo = np.array(E36.pilot_nodes(), int)
        np.random.default_rng(R.BUILD_SEED).shuffle(todo)
        np.save(os.path.join(out, "build8_nodes.npy"), todo)
        print(len(todo), "pilot nodes ->", os.path.join(out, "build8_nodes.npy"))
    else:
        R.plan_build(out)


def build_task(tid, ntask, out, wall=None, nproc=None, every=50, every_s=900.0):
    wall = int(wall or os.environ.get("WMTAB_WALL", "900"))
    nproc = int(nproc or os.environ.get("WMTAB_NPROC", os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    nodes = [tuple(int(x) for x in k) for k in np.load(os.path.join(out, "build8_nodes.npy"))[tid - 1::ntask]]
    path = os.path.join(out, f"build8_{tid:05d}.npz")
    have = R._unpack(path) if os.path.exists(path) else {}
    if any(r.get("levels") != LEVELS for r in have.values()):
        raise ValueError(f"{path} には印が {LEVELS} でない結果がある(場所を分ける)")
    todo = [k for k in nodes if k not in have]
    raw = os.path.join(os.environ.get("WMTAB_RAW", os.environ.get("TMPDIR", os.path.join(out, "raw"))), f"wmtab_{tid:05d}")
    shutil.rmtree(raw, ignore_errors=True)       # 途中で切れた節の出力が残っていると、公開コードは「出力がある」と見て終了する
    os.makedirs(raw, exist_ok=True)
    print(f"task {tid}/{ntask}: {len(nodes)} nodes, {len(have)} already saved, {len(todo)} to solve, {nproc} julia sessions, wall {wall} s/node, raw {raw}", flush=True)

    def save():
        tmp = path + ".tmp.npz"
        np.savez(tmp, **_pack(list(have.values()), wall))
        os.replace(tmp, path)

    term = []
    signal.signal(signal.SIGTERM, lambda signum, frame: term.append(signum))
    if not todo:
        print(f"task {tid}: {len(have)}/{len(nodes)} nodes saved", flush=True)
        return
    env = dict(os.environ, NL_MAX_WALL_SEC=str(wall), WM_SRC_DIR=SRC, NL_GW_KERR_DIR=KDIR, OPENBLAS_NUM_THREADS="1", JULIA_NUM_THREADS="1", OMP_NUM_THREADS="1")
    procs, queues = [], []
    for i in range(nproc):
        part = todo[i::nproc]
        if not part:
            continue
        jf = os.path.join(raw, f"jobs_{i}.tsv")
        open(jf, "w").write("".join("\t".join(node_args(k, os.path.join(raw, node_tag(k)))) + "\n" for k in part))
        lf = open(os.path.join(raw, f"jobs_{i}.log"), "w")
        procs.append(subprocess.Popen(["julia", "--project=" + ENV, os.path.join(HERE, "e36_wm_batch.jl"), jf], stdout=lf, stderr=subprocess.STDOUT, env=env))
        queues.append(list(part))
    t_start = last = time.time()
    n0 = len(have)
    while not term:
        moved = False
        for q in queues:                         # 1 本の julia は受け持ちを順に解くので、列の先頭だけを見ればよい
            while q and os.path.exists(os.path.join(raw, node_tag(q[0]), "done.txt")):
                k = q.pop(0)
                have[k] = node_record(k, os.path.join(raw, node_tag(k)))
                if have[k]["status"] == 2:           # 失敗した節は、公開コードの記録の終わりを残す(出力は消すので)
                    os.makedirs(os.path.join(out, "errors"), exist_ok=True)
                    try:
                        txt = open(os.path.join(raw, node_tag(k), "run.log"), errors="replace").read()
                    except OSError as e:
                        txt = repr(e)
                    open(os.path.join(out, "errors", node_tag(k) + ".log"), "w").write(txt[:3000] + "\n...\n" + txt[-6000:])
                if os.environ.get("WMTAB_KEEPLOG"):      # 節の run.log を <out>/logs に残す(調べ用。既定は残さない)
                    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
                    try:
                        shutil.copy(os.path.join(raw, node_tag(k), "run.log"), os.path.join(out, "logs", node_tag(k) + ".log"))
                    except OSError:
                        pass
                shutil.rmtree(os.path.join(raw, node_tag(k)), ignore_errors=True)
                moved = True
                if (len(have) - n0) % every == 0 or time.time() - last > every_s:
                    save()
                    last = time.time()
                    print(f"task {tid}: {len(have)}/{len(nodes)} nodes saved after {last - t_start:.0f} s", flush=True)
        alive = [p.poll() is None for p in procs]
        if not any(alive) and not moved:
            break
        if not moved:
            time.sleep(2.0)
    for p in procs:
        if p.poll() is None:
            p.terminate()
    for p in procs:
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            p.kill()
    left = sum(len(q) for q in queues)
    if left and not term:                        # julia が先に終わった(例外など): 残りの節は解いていない。記録だけ残し、投げ直せば続きから
        for i in range(len(procs)):
            print(f"task {tid}: julia {i} exit {procs[i].returncode}, log tail:", open(os.path.join(raw, f"jobs_{i}.log"), errors="replace").read()[-800:], flush=True)
    save()
    shutil.rmtree(raw, ignore_errors=True)
    print(f"task {tid}: {'SIGTERM, ' if term else ''}saved {len(have)}/{len(nodes)} nodes, {left} not solved, {time.time() - t_start:.0f} s", flush=True)


def part_same(out):
    """確かめ: この部品で作った節の結果を、E55 の見本の出力から E36 の部品で作った節の結果と比べる(同じ計算機なら同じになるはず)。"""
    import e36_wm_table as E36
    got = {}
    for f in sorted(glob.glob(os.path.join(out, "build8_[0-9]*.npz"))):
        got.update(R._unpack(f))
    rows = []
    for k, r in sorted(got.items()):
        ref = E36.node_record(k, os.path.join(E36.RUNS, "N9lm_t1", E36.node_tag(k)))
        if ref is None:
            continue
        both = np.isfinite(r["LT"]) & np.isfinite(ref["LT"])
        rows.append(dict(key=list(k), status=[r["status"], ref["status"]], tau_valid=[r["tau_valid"], ref["tau_valid"]], secs=[r["secs"], ref["secs"]],
                         same_nan=bool((np.isfinite(r["LT"]) == np.isfinite(ref["LT"])).all()), max_dLT=float(np.abs(r["LT"][both] - ref["LT"][both]).max()) if both.any() else 0.0,
                         max_dRZ=float(np.nanmax(np.abs(r["RZ"] - ref["RZ"]))) if np.isfinite(r["RZ"] - ref["RZ"]).any() else 0.0))
    full = [x for x in rows if x["status"] == [0, 0]]
    out_d = dict(nodes=len(rows), status_same=int(sum(x["status"][0] == x["status"][1] for x in rows)), both_full=len(full), max_dLT_full=max([x["max_dLT"] for x in full], default=None),
                 max_dRZ_full=max([x["max_dRZ"] for x in full], default=None), same_nan_full=int(sum(x["same_nan"] for x in full)),
                 secs_ratio_median=float(np.median([x["secs"][0] / x["secs"][1] for x in rows if x["secs"][1] > 0])), secs_sum=[float(sum(x["secs"][0] for x in rows)), float(sum(x["secs"][1] for x in rows))],
                 hosts=sorted({str(R._read_npz(f)["host"]) for f in glob.glob(os.path.join(out, "build8_[0-9]*.npz"))}), rows=rows)
    print(json.dumps({k: v for k, v in out_d.items() if k != "rows"}, indent=1))
    return out_d


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "plan":
        plan(a[1], pilot=len(a) > 2 and a[2] == "pilot")
    elif a[0] == "task":
        build_task(int(a[1]), int(a[2]), a[3])
    elif a[0] == "same":
        part_same(a[1])
    else:
        raise SystemExit(__doc__)
