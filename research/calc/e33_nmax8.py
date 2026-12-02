"""E33: 12 準位(8・10 準位 + 766・988)で足りるかを、公開コード(Witte & Mummery の Axion_SR)の打ち切り N_max = 8 で見る。

E32 は、12 準位の解を公開コードの N_max = 7(71 準位、12,287 過程)と比べた。N_max = 7 そのものが打ち切りに収束しているかは
見ていなかった(N_max = 5 → 6 → 7 は素直に近づいていない)。ここでは N_max = 8(106 準位、42,102 過程)で同じ点と同じ見本の節を
解き、(a) N_max = 7 と 8 の差(公開コードどうし。打ち切りだけのちがい)、(b) 12 準位の解と N_max = 8 の差を出す。
率の表は、公開の書庫 rate_sve/scattering_rates.tar.xz から N_max = 8 の一覧(load_rate_input_Nmax_8.txt)の分を取り出して使う。
公開コードのコードも表の値も、このリポジトリには写さない(残すのは、実行の結果から出した差と要約だけ)。

  python3 e33_nmax8.py wmnodes [並列 3] [1 節の時間の上限 1500 秒]   E32 の見本の 48 節を N_max = 8 で解く(Refs/code/wm_runs_nodes8)
  python3 e33_nmax8.py point      E31 の点(M = 10、chi0 = 0.9、alpha = 0.15、f = 1e15 GeV)で N_max = 5・6・7・8 と 12 準位を比べる
  python3 e33_nmax8.py wm12 [並列 4] [1 節の時間の上限 600 秒] [節の名前か -] [K12 か K10]
                                  同じ 48 節を、公開コードをこのノートの準位だけに絞って解く。K12 は 12 準位(印 110 の系の準位)で 48 節とも
                                  (Refs/code/wm_runs_nodes8k12)、K10 は 10 準位(印 108 の系の準位。311・522 がない)で、印 108 の 37 節
                                  (Refs/code/wm_runs_nodes8k10)
  python3 e33_nmax8.py eval       見本の節で、N_max = 8 と N_max = 7・5、公開コードの 12 準位、このノートの 12 準位の解を比べる
  python3 e33_nmax8.py levels     このノートの解が N_max = 8 と 0.03 より大きくちがう節で、N_max = 8 の解の中で大きく育つ準位を並べる

公開コードの 12 準位(wm12)は、公開コードの --keep_levels で準位を 211・311・322・411・422・433・511・522・533・544・766・988 に絞る
(絞った準位に触れる過程は公開コードが落とす。残るのは N_max = 8 の一覧のうち 210 過程)。率も解き手も公開コードのままなので、
N_max = 8 との差は準位の打ち切りだけ、このノートの解との差は準位の打ち切り以外(過程の拾い方・率・重力波の過程・解き手)を表す。
このノートの表は、節ごとに印 108(10 準位)か印 110(12 準位)の系で解く。eval の Kown は、節の印と同じ準位に絞った公開コードの解
(印 108 の節は K10、印 110 の節は K12)。

E31 の点の N_max = 8 の解は e30_wm_code.one_run((10.0, 0.9, 0.15, 1e15, 8)) で作る(Refs/code/wm_runs)。
入力: Refs/code/wm_runs・wm_runs_nodes・wm_runs_nodes7・wm_runs_nodes8(git に入れない)、out/work/e32(E32 の解、git に入れない)。
出力: out/e33.json。"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out")
CODE = os.path.join(HERE, "..", "..", "Refs", "code")
import kinn  # noqa: E402

TAU_USE = 0.13              # 表の使う範囲(mu T、eV yr)
DT_REL = 0.02               # 差を測るときに許す時刻のずれ(表の約束: 段差の時刻 2%)
TOL = 0.03                  # 表の約束: スピンの差
T_USE = (1e5, 1.4e10)       # 単体版の約束の年齢の範囲(yr。chisr.py、E18)
L12 = ("211", "311", "322", "411", "422", "433", "511", "522", "533", "544", "766", "988")   # このノートの 12 準位
L10 = tuple(x for x in L12 if x not in ("311", "522"))                                        # 印 108 の系の 10 準位(8 準位 + 766・988)
# 公開コードを絞る準位の組: 名前 -> (準位、N_max = 8 の一覧をその準位に絞ったもの(公開コードのフォルダに書く。git に入れない)、結果のフォルダ)
KSETS = {"K12": (L12, "load_rate_input_min_sub12n8.txt", "wm_runs_nodes8k12"), "K10": (L10, "load_rate_input_min_sub10n8.txt", "wm_runs_nodes8k10")}
K12_LIST, K12_DIR = KSETS["K12"][1:]


def save_part(key, val):
    path = os.path.join(OUT, "e33.json")
    d = json.load(open(path)) if os.path.exists(path) else {}
    d[key] = val
    json.dump(d, open(path, "w"), indent=1, default=float)


def node_items():
    """E32 の見本の節(止まった節 40 + 値が変わった節 8。N_max = 7 で解いたものと同じ)。"""
    out = []
    for f in sorted(glob.glob(os.path.join(CODE, "wm_runs_nodes7", "*", "node.json"))):
        d = json.load(open(f))
        out.append((d["group"], tuple(d["key"]), d["levels"]))
    return out


def part_wmnodes(nproc=3, wall=1500):
    """N_max = 7 の実行は 1 節 600 秒までだった。N_max = 8 は 1 呼び出しが約 2.5 倍かかるので、既定は 1500 秒まで。"""
    from concurrent.futures import ThreadPoolExecutor
    import e32_trunc as E
    items = node_items()
    print(len(items), "nodes,", nproc, "at a time, N_max 8, wall", wall, "s", flush=True)
    with ThreadPoolExecutor(nproc) as ex:
        for nm, st, sec in ex.map(lambda it: E.wm_node(it, wall=wall, nmax=8), items):
            print("%-24s %-8s %6.0f s" % (nm, st, sec), flush=True)


def write_k12_list(kset="K12"):
    """公開コードの N_max = 8 の一覧から、三つの準位がどれも kset の準位に入る過程だけを抜いて、公開コードのフォルダに書く(読み込みを速くするため。
    --keep_levels だけでも同じ過程が残る)。過程の数を返す。"""
    lv, lst, _ = KSETS[kset]
    src = os.path.join(CODE, "Axion_SR", "src", "rate_sve")
    keep = [ln for ln in open(os.path.join(src, "load_rate_input_Nmax_8.txt")) if len(ln.split()) >= 4 and all(x in lv for x in ln.split()[:3])]
    with open(os.path.join(src, lst), "w") as fo:
        fo.writelines(keep)
    return len(keep)


def wm12_node(item, wall=600, kset="K12"):
    """公開コードを、このノートの準位(kset = "K12": 印 110 の 12 準位、"K10": 印 108 の 10 準位)だけに絞って、表の節と同じ (M, chi0, alpha, f) で
    mu T <= 0.13 まで解く。"""
    lv, lst, sub = KSETS[kset]
    import subprocess
    import time
    import e32_trunc as E
    import reftab8 as R
    g, key, lev = item
    a, sig, f, M, cs, chi0 = R.node_params(*key)
    mu = a / (E.GNEW * M)
    d = os.path.join(CODE, sub, E.node_tag(key))
    if glob.glob(os.path.join(d, "Spin_*.dat")):
        return E.node_tag(key), "exists", 0.0
    os.makedirs(d, exist_ok=True)
    cmd = ["julia", "--project=" + E.ENVJ, os.path.join(HERE, "e30_wm_shim.jl"), "--MassBH", repr(float(M)), "--SpinBH", repr(float(chi0)), "--f_a", "%.6e" % f,
           "--alpha", repr(float(a)), "--Nmax", "8", "--keep_levels", ",".join("-".join(x) for x in lv), "--rate_input", lst,
           "--tau_max", "%.6e" % (0.13 / mu), "--n_times", "3000", "--t_save_start", "%.3e" % (1e-13 / mu), "--analytic_jac", "--outdir", os.path.abspath(d)]
    env = dict(os.environ, NL_MAX_WALL_SEC=str(wall))
    env.pop("WM_SRC_DIR", None)
    t0 = time.time()
    try:
        with open(os.path.join(d, "run.log"), "w") as fo:
            r = subprocess.run(cmd, stdout=fo, stderr=subprocess.STDOUT, timeout=wall * 4 + 300, env=env)
        st = "exit %d" % r.returncode
    except subprocess.TimeoutExpired:
        st = "timeout"
    return E.node_tag(key), st, time.time() - t0


def part_wm12(nproc=4, wall=600, only=None, kset="K12"):
    """kset = "K12" は 48 節とも、"K10" は印 108 の節(このノートの解が 10 準位の節)だけを解く。"""
    from concurrent.futures import ThreadPoolExecutor
    items = [it for it in node_items() if (only is None or "p%d_a%d_s%d_f%d_m%d" % it[1] == only) and (kset == "K12" or it[2] == 108)]
    print(len(items), "nodes,", nproc, "at a time,", kset, "in the public code,", write_k12_list(kset), "channels, wall", wall, "s", flush=True)
    with ThreadPoolExecutor(nproc) as ex:
        for nm, st, sec in ex.map(lambda it: wm12_node(it, wall=wall, kset=kset), items):
            print("%-24s %-8s %6.0f s" % (nm, st, sec), flush=True)


def read_wm(d):
    """公開コードの実行の結果: 時刻(yr)、スピン、ログの終わり方。なければ None。"""
    fs = glob.glob(os.path.join(d, "Spin_*.dat"))
    if not fs:
        return None
    bn = os.path.basename(fs[0])[5:]
    t, a = np.loadtxt(os.path.join(d, "Time_" + bn)), np.loadtxt(os.path.join(d, "Spin_" + bn))
    log = open(os.path.join(d, "run.log"), errors="replace").read()
    ret = [ln for ln in log.splitlines() if "solver retcode" in ln]
    ok = t > 0
    return dict(t=t[ok], chi=a[ok], success=bool(ret and "Success" in ret[-1]), retline=ret[-1][:160] if ret else "",
                n_levels=sum(1 for _ in open(os.path.join(d, "Modes_" + bn))))


def dist(T, ca, cb):
    """二つの解の差: 年齢ごとの |Δχ| の最大と、時刻のずれ DT_REL を許した最大(kinn._tol_dist)。"""
    d0 = np.abs(ca - cb)
    d2 = kinn._tol_dist(T, ca, cb, DT_REL)
    k = int(np.nanargmax(d2))
    return dict(max_abs=float(d0.max()), max_tol=float(np.nanmax(d2)), T_at_max=float(T[k]), chi_a=float(ca[k]), chi_b=float(cb[k]),
                end_a=float(ca[-1]), end_b=float(cb[-1]))


def cross(T, c, level):
    """スピン c(T) が初めて level 以下になる年齢(log T で直線補間)。ならなければ None。"""
    k = np.nonzero(c <= level)[0]
    if not len(k):
        return None
    i = int(k[0])
    if i == 0:
        return float(T[0])
    return float(np.exp(np.log(T[i - 1]) + (c[i - 1] - level) / (c[i - 1] - c[i]) * (np.log(T[i]) - np.log(T[i - 1]))))


def at(w, T):
    return np.interp(np.log(T), np.log(w["t"]), w["chi"], left=w["chi"][0])


# ---------- E31 の点 ----------
def wm12_point(M, chi0, alpha, lf):
    """E31 の点を、公開コードの 12 準位で解く(引数は e30_wm_code.one_run と同じで、--keep_levels と --rate_input を足す)。"""
    import subprocess
    import e30_wm_code as W
    d = os.path.join(CODE, "wm_runs", "M%g_c%g_a%g_f%.0e_N8k12" % (M, chi0, alpha, 10.0 ** lf))
    if not glob.glob(os.path.join(d, "Spin_*.dat")):
        os.makedirs(d, exist_ok=True)
        write_k12_list()
        cmd = ["julia", "--project=" + W.ENV, os.path.join(HERE, "e30_wm_shim.jl"), "--MassBH", repr(M), "--SpinBH", repr(chi0), "--f_a", "%.6e" % 10.0 ** lf,
               "--alpha", repr(alpha), "--Nmax", "8", "--keep_levels", ",".join("-".join(x) for x in L12), "--rate_input", K12_LIST,
               "--tau_max", "%.6e" % W.TAU_MAX, "--n_times", "3000", "--t_save_start", "1e-3", "--analytic_jac", "--gw_model", "nonrel", "--outdir", os.path.abspath(d)]
        with open(os.path.join(d, "run.log"), "w") as fo:
            subprocess.run(cmd, stdout=fo, stderr=subprocess.STDOUT, timeout=2400)
    return d


def part_point(M=10.0, chi0=0.9, alpha=0.15, lf=15.0):
    runs = {}
    for nm in ("N5", "N5_rinn5p1", "N6", "N7", "N8"):
        runs[nm] = read_wm(os.path.join(CODE, "wm_runs", "M%g_c%g_a%g_f%.0e_%s" % (M, chi0, alpha, 10.0 ** lf, nm)))
    runs["K12"] = read_wm(wm12_point(M, chi0, alpha, lf))
    z = np.load(os.path.join(OUT, "work", "e32", "a%g_f1e%g_M%g_c%g_10t_radau.npz" % (alpha, lf, M, chi0)))   # e32_trunc.py radau(全年齢)
    ok = z["t_yr"] > 0
    ours = dict(t=z["t_yr"][ok], chi=z["chi"][ok])
    T = np.geomspace(1e3, min(min(r["t"][-1] for r in runs.values()), ours["t"][-1]), 2000)
    out = dict(M=M, chi0=chi0, alpha=alpha, log10_f=lf, T_range_yr=[float(T[0]), float(T[-1])],
               runs={k: dict(n_levels=r["n_levels"], success=r["success"], chi_end=float(r["chi"][-1])) for k, r in runs.items()},
               ours_chi_end=float(ours["chi"][-1]), vs_N8={}, vs_N7={})
    for ref, key in (("N8", "vs_N8"), ("N7", "vs_N7")):
        cr = at(runs[ref], T)
        for nm, r in list(runs.items()) + [("ours_10t", ours)]:
            if nm != ref:
                out[key][nm] = dist(T, at(r, T), cr)
    save_part("point", out)
    print(json.dumps(out, indent=1))


# ---------- 見本の節 ----------
def _ours():
    """E32 の 12 準位の解(Radau と平均、上限 1e6): 節 -> 行(年齢の格子は reftab8.TAU_GRID の先頭 n_valid 個)。"""
    rows = {}
    for fn in ("nodes_stalled_cap1e+06.json", "nodes_solved_cap1e+06.json"):
        for r in json.load(open(os.path.join(OUT, "work", "e32", fn))):
            rows.setdefault(tuple(r["key"]), r)
    return rows


def part_eval():
    """行の名前: X_vs_Y は「X と Y の差」。N8・N7・N5 は公開コードの打ち切り、K12・K10 は公開コードを 12 準位・10 準位に絞った解、Kown は節の印と同じ
    準位に絞った公開コードの解(印 108 の節は K10、印 110 の節は K12)、ours はこのノートの解(節の印の系)。
    Kown_vs_N8 は準位の打ち切りだけの差(率も解き手も同じ)、ours_vs_Kown は同じ準位での、このノートと公開コードの差。"""
    import reftab8 as R
    ours = _ours()
    tau = R.TAU_GRID[(R.TAU_GRID >= 1e-12) & (R.TAU_GRID <= TAU_USE)]
    dirs = {"N5": "wm_runs_nodes", "N7": "wm_runs_nodes7", "N8": "wm_runs_nodes8", "K12": KSETS["K12"][2], "K10": KSETS["K10"][2]}
    allnm = list(dirs) + ["Kown", "ours"]
    pairs = [("N7", "N8"), ("N5", "N8"), ("K12", "N8"), ("K12", "N7"), ("Kown", "N8"), ("Kown", "N7"), ("K10", "K12"),
             ("ours", "N8"), ("ours", "N7"), ("ours", "N5"), ("ours", "K12"), ("ours", "Kown")]
    rows = []
    for g, key, lev in node_items():
        tag = "p%d_a%d_s%d_f%d_m%d" % key
        nd = json.load(open(os.path.join(CODE, "wm_runs_nodes7", tag, "node.json")))
        mu = nd["mu"]
        w = {nm: read_wm(os.path.join(CODE, sub, tag)) for nm, sub in dirs.items()}
        w["Kown"] = w["K10"] if lev == 108 else w["K12"]
        sol, end = {}, {}                       # 解(年齢 -> スピン)と、解が届いた mu T
        for nm, x in w.items():
            if x is not None:
                sol[nm], end[nm] = (lambda T, x=x: at(x, T)), float(x["t"][-1] * mu)
        o = ours.get(key)
        if o is not None and o["n_valid"] > 1:
            to, co = R.TAU_GRID[:o["n_valid"]], np.array(o["chi"])
            ok = to > 0
            sol["ours"], end["ours"] = (lambda T, to=to[ok], co=co[ok]: np.interp(np.log(T), np.log(to / mu), co, left=co[0])), float(o["tau_valid"])
        row = dict(group=g, key=list(key), levels=lev, alpha=nd["alpha"], log10_f=float(np.log10(nd["f"])), M=nd["M"], chi0=nd["chi0"],
                   tau_end={nm: end.get(nm) for nm in allnm},
                   wm_success={nm: (x["success"] if x else None) for nm, x in w.items()})
        for a, b in pairs:
            if a in sol and b in sol:
                t = tau[tau <= min(end[a], end[b]) * 1.0000001]
                if len(t) >= 2:
                    ca, cb = sol[a](t / mu), sol[b](t / mu)
                    d = dist(t / mu, ca, cb)
                    d["common_tau_end"] = float(t[-1])
                    su = (t / mu >= T_USE[0]) & (t / mu <= T_USE[1])      # 約束の年齢の範囲(1e5--1.4e10 yr)の中だけの差
                    d["max_tol_use"] = float(np.nanmax(kinn._tol_dist(t[su] / mu, ca[su], cb[su], DT_REL))) if su.sum() >= 2 else None
                    d["full_use"] = bool(su.sum() >= 2 and (t[-1] >= tau[-1] * 0.999999 or t[-1] / mu >= T_USE[1] * 0.98))   # その範囲の端まで比べられた
                    if d["max_tol"] > TOL:      # 差が大きい組: 差が最大の年齢での二つのスピンの中点を、それぞれの解が初めて下回る年齢(落ちる時刻のずれを見る)
                        d["chi_mid"] = 0.5 * (d["chi_a"] + d["chi_b"])
                        d["t_cross_a"], d["t_cross_b"] = cross(t / mu, ca, d["chi_mid"]), cross(t / mu, cb, d["chi_mid"])
                    d["full"] = bool(t[-1] >= tau[-1] * 0.999999)          # 表の使う範囲の端まで比べられた
                    row["%s_vs_%s" % (a, b)] = d
        rows.append(row)
        f = lambda k: "-" if row.get(k) is None else "%.3f%s" % (row[k]["max_tol"], "" if row[k]["full"] else " (to %.1g)" % row[k]["common_tau_end"])   # noqa: E731
        print("%-7s %-20s %d a %.3f lf %5.2f M %3.0f | N7-N8 %s | K12-N8 %s | Kown-N8 %s | Kown-N7 %s | K10-K12 %s | ours-N8 %s | ours-Kown %s | ours-N7 %s" % (
            g, key, lev, row["alpha"], row["log10_f"], row["M"], f("N7_vs_N8"), f("K12_vs_N8"), f("Kown_vs_N8"), f("Kown_vs_N7"), f("K10_vs_K12"),
            f("ours_vs_N8"), f("ours_vs_Kown"), f("ours_vs_N7")), flush=True)

    def summ(k, sel=lambda r: True, need_full=False, detail=True, q="max_tol", fq="full"):
        v = [r for r in rows if sel(r) and r.get(k) is not None and r[k][q] is not None and (not need_full or r[k][fq])]
        y = np.array([r[k][q] for r in v])
        out = dict(n=len(v), within_0p01=int((y <= 0.01).sum()), within_0p03=int((y <= TOL).sum()), max=float(y.max()) if len(y) else None,
                   median=float(np.median(y)) if len(y) else None)
        if detail:
            out["above_0p03"] = [dict(key=r["key"], group=r["group"], alpha=r["alpha"], log10_f=r["log10_f"], M=r["M"], **{q: r[k][q] for q in (
                "max_tol", "max_tol_use", "max_abs", "T_at_max", "chi_a", "chi_b", "end_a", "end_b", "common_tau_end", "chi_mid", "t_cross_a", "t_cross_b")})
                                 for r in v if r[k][q] > TOL]
        return out
    keys = ["%s_vs_%s" % ab for ab in pairs]
    groups = sorted({r["group"] for r in rows})
    out = dict(n_nodes=len(rows), tau_last=float(tau[-1]),
               n_by_levels={str(c): int(sum(r["levels"] == c for r in rows)) for c in (108, 110)},
               to_end={nm: int(sum(1 for r in rows if r["tau_end"][nm] is not None and r["tau_end"][nm] >= tau[-1] * 0.999999)) for nm in allnm},
               all={k: summ(k) for k in keys}, to_0p13={k: summ(k, need_full=True) for k in keys},
               by_group={g: dict(n=int(sum(r["group"] == g for r in rows)), **{k: summ(k, sel=lambda r, g=g: r["group"] == g, need_full=True, detail=False) for k in keys})
                         for g in groups}, rows=rows)
    import reftab8 as R8
    inreg = lambda r: r["alpha"] >= R8.REGION_A_MIN - 1e-9 and r["log10_f"] >= R8.REGION_LF_MIN - 1e-9   # noqa: E731  E32 で値が変わった範囲
    out["by_region"] = {nm: dict(n=int(sum(sel(r) for r in rows)), **{k: summ(k, sel=sel, need_full=True, detail=False) for k in keys})
                        for nm, sel in (("in", inreg), ("out", lambda r: not inreg(r)))}
    # 約束の年齢の範囲(1e5--1.4e10 yr)の中だけで測った差(mu T <= 0.13 の先が宇宙年齢より長い節では、こちらが使う範囲)
    out["use_range"] = dict(T_yr=list(T_USE), all={k: summ(k, need_full=True, q="max_tol_use", fq="full_use") for k in keys},
                            **{nm: {k: summ(k, sel=sel, need_full=True, detail=False, q="max_tol_use", fq="full_use") for k in keys}
                               for nm, sel in (("in", inreg), ("out", lambda r: not inreg(r)))})
    save_part("eval", out)
    print(json.dumps({k: v for k, v in out.items() if k not in ("rows", "all")}, indent=1))


def part_levels():
    """このノートの解・公開コードを節の準位に絞った解・N_max = 7 のどれかが N_max = 8 と 0.03 より大きくちがう節(表の使う範囲の端まで比べられたもの)で、
    N_max = 8・7 の解と、節の準位に絞った解の中の準位の大きさを見る。States の値(準位ごとの占有、公開コードの単位)に m を掛けたものの、年齢を通した
    最大を並べる。節の準位(印 108 は 10 準位、印 110 は 12 準位)の外の準位が大きく育つなら、差は準位の不足の候補になる。in12 は「節の準位に入る」の印。"""
    ev = json.load(open(os.path.join(OUT, "e33.json")))["eval"]
    res = []
    for r in ev["rows"]:
        if not any(r.get(k) and r[k]["full"] and r[k]["max_tol"] > TOL for k in ("ours_vs_N8", "Kown_vs_N8", "K12_vs_N8", "N7_vs_N8")):
            continue
        kown = "K10" if r["levels"] == 108 else "K12"
        own = KSETS[kown][0]
        tag = "p%d_a%d_s%d_f%d_m%d" % tuple(r["key"])
        ent = dict(key=r["key"], levels=r["levels"], alpha=r["alpha"], log10_f=r["log10_f"], M=r["M"], chi0=r["chi0"], runs={})
        for nm, sub in (("N8", "wm_runs_nodes8"), ("N7", "wm_runs_nodes7"), (kown, KSETS[kown][2])):
            fs = glob.glob(os.path.join(CODE, sub, tag, "States_*.dat"))
            if not fs:
                continue
            bn = os.path.basename(fs[0])[7:]
            modes = np.loadtxt(os.path.join(CODE, sub, tag, "Modes_" + bn))[:, :3].astype(int)
            st = np.loadtxt(fs[0])
            mx = st.max(axis=1) * modes[:, 2]
            order = np.argsort(-mx)[:8]
            lab = ["%d%d%d" % tuple(m) if max(m) < 10 else "%d-%d-%d" % tuple(m) for m in modes]
            in12 = np.array([x in own for x in lab])                    # 節の印の系の準位に入るか
            ent["runs"][nm] = dict(top=[dict(level=lab[i], m_eps_max=float(mx[i]), in12=bool(in12[i])) for i in order],
                                   max_in12=float(mx[in12].max()), max_out12=float(mx[~in12].max()) if (~in12).any() else None,
                                   top_out12=[dict(level=lab[i], m_eps_max=float(mx[i])) for i in np.argsort(-np.where(in12, 0, mx))[:4]] if (~in12).any() else [])
            print(tag, nm, "| top:", " ".join("%s%s %.2e" % (lab[i], "" if in12[i] else "*", mx[i]) for i in order),
                  "| outside 12:", " ".join("%s %.1e" % (d["level"], d["m_eps_max"]) for d in ent["runs"][nm]["top_out12"]), flush=True)
        res.append(ent)
    save_part("levels", res)


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    if part == "wmnodes":
        part_wmnodes(int(sys.argv[2]) if len(sys.argv) > 2 else 3, int(sys.argv[3]) if len(sys.argv) > 3 else 1500)
    elif part == "wm12":
        part_wm12(int(sys.argv[2]) if len(sys.argv) > 2 else 4, int(sys.argv[3]) if len(sys.argv) > 3 else 600,
                  sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] != "-" else None, sys.argv[5] if len(sys.argv) > 5 else "K12")
    elif part == "point":
        part_point()
    elif part == "eval":
        part_eval()
    elif part == "levels":
        part_levels()
    else:
        raise SystemExit(__doc__)
