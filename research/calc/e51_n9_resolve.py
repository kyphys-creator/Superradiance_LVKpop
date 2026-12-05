"""E51: n = 9 の l = m の 7 準位(911–977)を足して、照合の 60 点を公開コードで解き直す(ユーザー「解き直しの準備」、2026-12-03)。

公開コードは、--Nmax 9 で n <= 9 の準位の全部(と打ち切りの準位)を並べるが、自己相互作用と重力波の過程がつくのは --rate_input の一覧に出てくる
準位だけである(solve_system_unified.jl の scattering_levels)。超放射の表のない準位は育たない。したがって
  --Nmax 9 --rate_input <N_max = 8 の一覧 + 足す準位が関わる過程> --gw_table_nmax 9lm
で、「N_max = 8 の 106 準位 + 7 準位」の解になる(E48 のユーザーの決定: 足すのは 7 準位だけ、「15」の一覧にだけある N_max = 8 の準位どうしの
1,622 過程は入れない)。

  mksrc  : 入力一式を作る。
           (1) 公開コードの写し Refs/code/wm_n9(コードは wm_zerofix と同じ。rate_sve に、E49 の超放射の表(sr_tables_n9_v1)、113 準位の
               平らな時空の重力波の一覧(E50 の gw_nr_rates_Nmax_9lm.txt)、過程の一覧 load_rate_input_n8p7.txt を足す)
           (2) 重力波の Teukolsky の表のフォルダ Refs/code/gw_kerr_n9(gw_kerr_all の表 + E50 の 1,015 表。リンク。同じ対が両方にあれば gw_kerr_all の側)
  run [並列] [秒] [pid,...] : 60 点を解く(ほかの設定は E45 の N8kerr_all と同じ。結果は wm_runs_pts/pid<番号>/N9lm)
  eval   : 新しい解(N9lm)を、E45 の解(N8kerr_all)と、このノートの運動論の解と比べる(比べ方は E42 の eval と同じ)。足した 7 準位の占有の最大、
           表がついた過程の数
実行: research/calc から。出力: out/e51.json。公開コードの表・一覧の中身はリポジトリに写さない(数だけ)。
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out")
import e40_kerr_tables as E40  # noqa: E402
import e41_kerr_resolve as E41  # noqa: E402
import e42_zero_fix as E42  # noqa: E402
import e45_gw_all_resolve as E45  # noqa: E402
import e48_n9_cost as E48  # noqa: E402

CODE = E42.CODE
N9SRC = os.path.join(CODE, "wm_n9", "src")
KDIR = os.path.join(CODE, "gw_kerr_n9")
SRTAB = os.path.join(CODE, "sr_tables_n9_v1")
GW9LM = os.path.join(OUT, "work", "e50", "gw_nr_rates_Nmax_9lm.txt")
RIN = "load_rate_input_n8p7.txt"
KIND = "N9lm"


def save_part(key, val):
    path = os.path.join(OUT, "e51.json")
    d = json.load(open(path)) if os.path.exists(path) else {}
    d[key] = val
    json.dump(d, open(path, "w"), indent=1, default=float)


def part_mksrc():
    rs = os.path.join(N9SRC, "rate_sve")
    if not os.path.isdir(N9SRC):
        shutil.copytree(E42.FIXSRC, N9SRC, symlinks=True)
    # (1a) 超放射の表
    sr = sorted(f for f in os.listdir(SRTAB) if f.startswith("Imag_"))
    for f in sr:
        assert not os.path.lexists(os.path.join(rs, f)) or not os.path.islink(os.path.join(rs, f)), f     # 付いてきた表を置き換えない
        shutil.copy2(os.path.join(SRTAB, f), os.path.join(rs, f))
    # (1b) 平らな時空の重力波の一覧
    shutil.copy2(GW9LM, os.path.join(rs, os.path.basename(GW9LM)))
    # (1c) 過程の一覧: N_max = 8 の一覧の行をそのまま + 「15」の一覧のうち、足す準位を含み、ほかは N_max = 8 の準位だけの行
    l8 = [ln for ln in open(os.path.join(E48.SVE0, "load_rate_input_Nmax_8.txt")) if len(ln.split()) >= 4]
    l15 = [ln for ln in open(os.path.join(E48.SVE0, "load_rate_input_Nmax_15.txt")) if len(ln.split()) >= 4]
    L8 = E48.levels_of([ln.split()[:4] for ln in l8])
    allowed = L8 | set(E48.NEW)
    k8 = {tuple(ln.split()[:4]) for ln in l8}
    add = [ln for ln in l15 if tuple(ln.split()[:4]) not in k8 and any(x in E48.NEW for x in ln.split()[:4])
           and all(x in allowed or x in ("BH", "Inf") for x in ln.split()[:4])]
    open(os.path.join(rs, RIN), "w").writelines(l8 + add)
    lev = E48.levels_of([ln.split()[:4] for ln in l8 + add])
    # 足した過程の率の表が写しにあるか(名前は <a>_<b>_<c>_<BH|Inf>_... で始まる)
    names = os.listdir(rs)
    pre = {"_".join(n.split("_")[:4]) for n in names}
    fmt = lambda s: s                                                                                    # noqa: E731
    miss = [ln.split()[:4] for ln in add if "_".join(fmt(x) for x in ln.split()[:4]) not in pre]
    # (2) Teukolsky の表のフォルダ
    os.makedirs(KDIR, exist_ok=True)
    n_all = n_new = 0
    dup = []
    have = set()
    for d, new in ((E45.KDIR, False), (os.path.join(CODE, "gw_kerr_n9pilot", "tables"), True), (os.path.join(CODE, "gw_kerr_n9prod", "tables"), True)):
        for k, p in E40.tables(d).items():
            pair = (k[0], frozenset((k[1], k[2])))
            if pair in have:                    # 付いてきた表と同じ対(gw_kerr_all の側を残す。E45 の決め方と同じ)
                dup.append("%s %s %s" % (k[0], E40.lab(k[1]), E40.lab(k[2])))
                continue
            have.add(pair)
            dst = os.path.join(KDIR, os.path.basename(p))
            if not os.path.lexists(dst):
                os.symlink(os.path.abspath(p), dst)
            n_all += 1
            n_new += new
    same_code = all(open(os.path.join(E42.SRC0, f), "rb").read() == open(os.path.join(N9SRC, f), "rb").read()
                    for f in ("solve_system_unified.jl", "load_rates.jl", "solve_sr_rates.jl", "state_utils.jl", os.path.join("Nlevels_Runs", "run_Nlevels.jl")))
    out = dict(sr_tables=sr, sr_levels=sorted({f.split("_")[-1].split(".")[0] for f in sr}), rate_lines_n8=len(l8), rate_lines_added=len(add), rate_lines=len(l8) + len(add),
               levels=len(lev), levels_n8=len(L8), added_rate_files_missing=len(miss), missing_examples=miss[:5], gw_flat_rows=sum(1 for ln in open(GW9LM) if ln[0] != "#"),
               kerr_tables=n_all, kerr_tables_new=n_new, kerr_dup_kept_old=len(dup), kerr_dup=dup, kerr_files=len([f for f in os.listdir(KDIR) if f.endswith(".dat")]), same_code=bool(same_code))
    save_part("mksrc", out)
    print(json.dumps(out, indent=1))


def part_run(nproc=3, wall=1500, only=None):
    assert os.path.isdir(N9SRC) and os.path.isdir(KDIR), "run mksrc first"
    job0 = E41.job

    def job(pt):
        d, args = job0(pt)
        i = args.index("--Nmax")
        args[i + 1] = "9"
        return d, args + ["--rate_input", os.path.join(N9SRC, "rate_sve", RIN), "--gw_table_nmax", "9lm"]

    E41.job, E41.KDIR, E42.KIND, E42.FIXSRC = job, KDIR, KIND, N9SRC      # E42 の run を、写し・表のフォルダ・引数・結果の名前だけ変えて使う
    E42.part_run(nproc, wall, only)


def part_eval():
    import numpy as np
    import e35_wm_points as E35
    import e39_level_growth as G
    E42.KIND0, E42.KIND, E42.save_part = "N8kerr_all", KIND, save_part
    E42.part_eval()
    new = [(9, k, k) for k in range(1, 8)]
    rows, ch = [], []
    for pt in E35.points():
        a, b = G.read_run(E35.run_dir(pt, "N8kerr_all")), G.read_run(E35.run_dir(pt, KIND))
        ub = {m: float(b["u"][i].max()) for i, m in enumerate(b["modes"])}
        ua = {m: float(a["u"][i].max()) for i, m in enumerate(a["modes"])}
        top = max(ub.values())
        best = max(new, key=lambda k: ub[k])
        # 前の解で育った準位(最大の 1e-3 倍以上)の占有の最大が、新しい解でどれだけ変わったか
        big = [m for m in ua if ua[m] >= 1e-3 * max(ua.values())]
        chg = max(abs(np.log(ub[m] / ua[m])) for m in big)
        rows.append(dict(pid=pt["pid"], alpha=pt["alpha"], log10_f=float(np.log10(pt["f"])), top=top, new_max={G.label(k): ub[k] for k in new},
                         best=G.label(best), best_over_top=ub[best] / top, active=bool(top > 1e-20),
                         grown_new=[G.label(k) for k in new if top > 1e-20 and ub[k] >= 1e-3 * top],          # 雲が育たない点(最大が種のまま)は数えない
                         max_abs_dln_umax_of_grown=float(chg), n_modes=len(b["modes"])))
        ch.append(E41.kerr_channels(E35.run_dir(pt, KIND)))
    ch = np.array(ch)
    r = np.array([x["best_over_top"] for x in rows if x["active"]])
    out = dict(points=len(rows), active_points=int(sum(x["active"] for x in rows)), grown_new_points=[dict(pid=x["pid"], levels=x["grown_new"]) for x in rows if x["grown_new"]],
               best_over_top_max=float(r.max()), best_over_top_above=dict((str(t), int((r >= t).sum())) for t in (1e-3, 1e-6, 1e-12, 1e-30)),
               best_counts={k: int(sum(x["best"] == k for x in rows if x["active"] and x["best_over_top"] >= 1e-12)) for k in sorted({x["best"] for x in rows})},
               dln_umax_grown_above_1=[dict(pid=x["pid"], dln=x["max_abs_dln_umax_of_grown"]) for x in rows if x["max_abs_dln_umax_of_grown"] > 1],
               channels=dict(ann_tabled=int(ch[:, 0].sum()), ann=int(ch[:, 1].sum()), tr_tabled=int(ch[:, 2].sum()), tr=int(ch[:, 3].sum()),
                             tr_all_tabled_points=int((ch[:, 2] == ch[:, 3]).sum()), levels_min=int(ch[:, 4].min()), levels_max=int(ch[:, 4].max())),
               rows=rows)
    save_part("levels", out)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
    for x in sorted([x for x in rows if x["active"]], key=lambda x: -x["best_over_top"])[:10]:
        print("pid %-9d a %.3f lf %5.2f | %s %.1e (top %.1e, ratio %.1e) | dln u_max of grown %.3f" % (x["pid"], x["alpha"], x["log10_f"], x["best"], x["new_max"][x["best"]], x["top"],
                                                                                   x["best_over_top"], x["max_abs_dln_umax_of_grown"]))


if __name__ == "__main__":
    a = sys.argv[2:]
    if sys.argv[1] == "mksrc":
        part_mksrc()
    elif sys.argv[1] == "eval":
        part_eval()
    elif sys.argv[1] == "run":
        part_run(int(a[0]) if a else 3, int(a[1]) if len(a) > 1 else 1500, [int(x) for x in a[2].split(",")] if len(a) > 2 else None)
