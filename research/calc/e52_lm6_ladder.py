"""E52: l = m = 6 の列を n = 15 まで足して(10-6-6 ... 15-6-6 の 6 準位)、E51 の解(N_max = 8 の 106 準位 + 911–977)と比べる
(ユーザー「l=m=6 を調べる」、2026-12-03)。E51 で 966 が育ったので、その上が育つか、スピンが動くかを見る。

足した 6 準位の重力波は、Teukolsky の表がまだないので、平らな時空の式のままである(公開コードは、表のある対だけ掛け替える)。これは最初の見当で、
表を作るかどうかは結果を見て決める。
  lists  : 平らな時空の一覧(e52_gw_flat.jl で作った out/work/e52/gw_nr_rates_Nmax_15.txt)から、119 準位(E51 の 113 + 6)だけの行を取り出す
           (out/work/e52/gw_nr_rates_Nmax_15lm6.txt)。足した準位が関わる対の数
  mksrc  : 入力一式。公開コードの写し Refs/code/wm_lm6(E51 の wm_n9 と同じ + 超放射の表 sr_tables_lm6 + 119 準位の重力波の一覧 + 過程の一覧
           load_rate_input_n8p7lm6.txt = E51 の一覧 +「15」の一覧のうち、足す準位を含み、ほかは 113 準位だけの行)
  run [並列] [秒] [pid,...] : 解く(--Nmax 15 --rate_input ... --gw_table_nmax 15lm6。Teukolsky の表のフォルダは E51 と同じ gw_kerr_n9。
           結果は wm_runs_pts/pid<番号>/N15lm6)
  eval   : E51 の解(N9lm)と比べる(スピン、足した準位の占有)
実行: research/calc から。出力: out/e52.json。公開コードの表・一覧の中身はリポジトリに写さない(数だけ)。
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out")
WORK = os.path.join(OUT, "work", "e52")
import e41_kerr_resolve as E41  # noqa: E402
import e42_zero_fix as E42  # noqa: E402
import e48_n9_cost as E48  # noqa: E402
import e50_n9_gw_tables as E50  # noqa: E402
import e51_n9_resolve as E51  # noqa: E402

CODE = E42.CODE
SRC = os.path.join(CODE, "wm_lm6", "src")
SRTAB = os.path.join(CODE, "sr_tables_lm6")
NEW = [(n, 6, 6) for n in range(10, 16)]
NEWS = ["%d-6-6" % n for n in range(10, 16)]
NR15 = os.path.join(WORK, "gw_nr_rates_Nmax_15.txt")
GWTAG = "15lm6"
GWLIST = os.path.join(WORK, "gw_nr_rates_Nmax_%s.txt" % GWTAG)
RIN = "load_rate_input_n8p7lm6.txt"
KIND0, KIND = "N9lm", "N15lm6"


def save_part(key, val):
    path = os.path.join(OUT, "e52.json")
    d = json.load(open(path)) if os.path.exists(path) else {}
    d[key] = val
    json.dump(d, open(path, "w"), indent=1, default=float)


def part_lists():
    old = {s for _, a, b, _ in E50.rows(E51.GW9LM) for s in (a, b)}
    allowed = old | set(NEW)
    keep, pairs, n15 = [], {"ann": set(), "tr": set()}, 0
    for kind, a, b, ln in E50.rows(NR15):
        n15 += 1
        if a in allowed and b in allowed:
            keep.append(ln)
            if a in NEW or b in NEW:
                pairs[kind].add(frozenset((a, b)))
    with open(GWLIST, "w") as f:
        f.write("# GW NR rates: rows of the Nmax=15 list whose levels are in the Nmax=8 list, 911-977 or 10-6-6 ... 15-6-6\n")
        f.writelines(keep)
    k9 = {(k, a, b) for k, a, b, _ in E50.rows(E51.GW9LM)}
    k15 = {(k, a, b) for k, a, b, ln in E50.rows(GWLIST)}
    lm = lambda p: all(s[1] == s[2] for s in p)                                                        # noqa: E731
    out = dict(levels_old=len(old), levels=len(allowed), flat15_rows=n15, rows=len(keep), rows_old=len(k9), old_all_included=len(k9 - k15) == 0, added_rows=len(k15 - k9),
               tr_pairs=len(pairs["tr"]), ann_pairs=len(pairs["ann"]), ann_lm_pairs=sum(1 for p in pairs["ann"] if lm(p)))
    save_part("lists", out)
    print(json.dumps(out, indent=1))


def part_mksrc():
    rs = os.path.join(SRC, "rate_sve")
    if not os.path.isdir(SRC):
        shutil.copytree(E51.N9SRC, SRC, symlinks=True)
    sr = sorted(f for f in os.listdir(SRTAB) if f.startswith("Imag_"))
    for f in sr:
        assert not os.path.islink(os.path.join(rs, f)), f                                                # 付いてきた表を置き換えない
        shutil.copy2(os.path.join(SRTAB, f), os.path.join(rs, f))
    shutil.copy2(GWLIST, os.path.join(rs, os.path.basename(GWLIST)))
    l0 = [ln for ln in open(os.path.join(E51.N9SRC, "rate_sve", E51.RIN)) if len(ln.split()) >= 4]
    l15 = [ln for ln in open(os.path.join(E48.SVE0, "load_rate_input_Nmax_15.txt")) if len(ln.split()) >= 4]
    L0 = E48.levels_of([ln.split()[:4] for ln in l0])
    allowed = L0 | set(NEWS)
    assert all(x in E48.levels_of([ln.split()[:4] for ln in l15]) for x in NEWS)
    k0 = {tuple(ln.split()[:4]) for ln in l0}
    add = [ln for ln in l15 if tuple(ln.split()[:4]) not in k0 and any(x in NEWS for x in ln.split()[:4])
           and all(x in allowed or x in ("BH", "Inf") for x in ln.split()[:4])]
    open(os.path.join(rs, RIN), "w").writelines(l0 + add)
    pre = {"_".join(n.split("_")[:4]) for n in os.listdir(rs)}
    miss = [ln.split()[:4] for ln in add if "_".join(ln.split()[:4]) not in pre]
    import collections
    per = collections.Counter(x for ln in add for x in set(ln.split()[:4]) if x in NEWS)
    out = dict(sr_tables=len(sr), sr_levels=sorted({f.split("_")[-1].rsplit(".", 1)[0] for f in sr}), rate_lines_old=len(l0), rate_lines_added=len(add), rate_lines=len(l0) + len(add),
               levels=len(E48.levels_of([ln.split()[:4] for ln in l0 + add])), added_by_level=dict(per), added_rate_files_missing=len(miss), missing_examples=miss[:5],
               sr_meta={k: {x: v[x] for x in ("fail", "not_converged", "zero_rows", "alpha_nodes_ok_upto")} for k, v in json.load(open(os.path.join(SRTAB, "build_meta.json"))).items() if isinstance(v, dict)})
    save_part("mksrc", out)
    print(json.dumps(out, indent=1))


def part_run(nproc=3, wall=1500, only=None):
    assert os.path.isdir(SRC), "run mksrc first"
    job0 = E41.job

    def job(pt):
        d, args = job0(pt)
        args[args.index("--Nmax") + 1] = "15"
        return d, args + ["--rate_input", os.path.join(SRC, "rate_sve", RIN), "--gw_table_nmax", GWTAG]

    E41.job, E41.KDIR, E42.KIND, E42.FIXSRC = job, E51.KDIR, KIND, SRC
    E42.part_run(nproc, wall, only)


def part_eval():
    import numpy as np
    import e35_wm_points as E35
    import e39_level_growth as G
    E42.KIND0, E42.KIND, E42.save_part = KIND0, KIND, save_part
    E42.part_eval()
    new9 = [(9, k, k) for k in range(1, 8)]
    rows = []
    for pt in E35.points():
        a, b = G.read_run(E35.run_dir(pt, KIND0)), G.read_run(E35.run_dir(pt, KIND))
        if a is None or b is None:
            continue
        ua = {m: float(a["u"][i].max()) for i, m in enumerate(a["modes"])}
        ub = {m: float(b["u"][i].max()) for i, m in enumerate(b["modes"])}
        top = max(ub.values())
        act = bool(top > 1e-20)
        big = [m for m in ua if ua[m] >= 1e-3 * max(ua.values())]
        rows.append(dict(pid=pt["pid"], alpha=pt["alpha"], log10_f=float(np.log10(pt["f"])), top=top, active=act, new_max={G.label(k): ub[k] for k in NEW},
                         lm6={G.label(k): ub[k] for k in [(7, 6, 6), (8, 6, 6), (9, 6, 6)] + NEW}, lm6_before={G.label(k): ua[k] for k in [(7, 6, 6), (8, 6, 6), (9, 6, 6)]},
                         grown_new=[G.label(k) for k in NEW if act and ub[k] >= 1e-3 * top], grown_n9=[G.label(k) for k in new9 if act and ub[k] >= 1e-3 * top],
                         best_over_top=max(ub[k] for k in NEW) / top, max_abs_dln_umax_of_grown=float(max(abs(np.log(ub[m] / ua[m])) for m in big)), n_modes=len(b["modes"]),
                         channels=E41.kerr_channels(E35.run_dir(pt, KIND))))
    r = np.array([x["best_over_top"] for x in rows if x["active"]])
    out = dict(points=len(rows), active_points=int(sum(x["active"] for x in rows)), grown_new_points=[dict(pid=x["pid"], levels=x["grown_new"]) for x in rows if x["grown_new"]],
               best_over_top_max=float(r.max()), best_over_top_above={str(t): int((r >= t).sum()) for t in (1e-3, 1e-6, 1e-12)},
               dln_umax_grown_above_1=[dict(pid=x["pid"], dln=x["max_abs_dln_umax_of_grown"]) for x in rows if x["max_abs_dln_umax_of_grown"] > 1], rows=rows)
    save_part("levels", out)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
    for x in sorted([x for x in rows if x["active"]], key=lambda x: -x["best_over_top"])[:12]:
        print("pid %-9d a %.3f lf %5.2f | top %.1e | before: %s | now: %s | dln %.2f" % (x["pid"], x["alpha"], x["log10_f"], x["top"], " ".join("%s %.0e" % kv for kv in x["lm6_before"].items()),
                                                                                 " ".join("%s %.0e" % kv for kv in x["lm6"].items()), x["max_abs_dln_umax_of_grown"]))


if __name__ == "__main__":
    a = sys.argv[2:]
    if sys.argv[1] == "run":
        part_run(int(a[0]) if a else 3, int(a[1]) if len(a) > 1 else 1500, [int(x) for x in a[2].split(",")] if len(a) > 2 else None)
    else:
        {"lists": part_lists, "mksrc": part_mksrc, "eval": part_eval}[sys.argv[1]]()
