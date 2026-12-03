"""E48: n = 9 の l = m の準位(911–977)を公開コードの N_max = 8 の一覧に足すのに、何を作る必要があるかを数える。何も作らない。
  count  : 準位、自己相互作用の過程(配られている「15」の一覧から)、重力波の表の数と時間の目安(E44 の実測の平均から)、
           配られている超放射の表の格子、平らな時空の一覧の作り直しの確かめ、超放射の 1 点の値を Leaver と比べる
入力(どれもリポジトリの外、out/work/e48):
  sr_time.log  : e48_sr_time.jl の出力(公開コードの eigensys_Cheby を 1 点ずつ、3 回)
  sr_conv.log  : e48_sr_conv.jl の出力(833 の 1 点で点数と角度の打ち切りを変えた 2 回。3 本を同時に流したので時間は 1 本ずつより長いかもしれない)
  gw_flat.log, gw_nr_test_Nmax_{5,6,7}.txt : e48_gw_flat.jl の出力
実行: research/calc から  python3 e48_n9_cost.py count。出力: out/e48.json
公開コードの表の値そのものは書き出さない(比だけ)。
"""
import glob
import json
import os
import re
import sys

import numpy as np

import leaver
import sr

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
WORK = os.path.join(OUT, "work", "e48")
CODE = os.path.join(HERE, "..", "..", "Refs", "code")
SVE0 = os.path.join(CODE, "Axion_SR", "src", "rate_sve")       # 配られたままの一覧
SVE = os.path.join(CODE, "wm_zerofix", "src", "rate_sve")       # 解くのに使っている写し(超放射の表、平らな時空の一覧)
NEW = ["911", "922", "933", "944", "955", "966", "977"]
SR_CALLS = dict(alpha_pts=10, a_pts=14, bisect_tol=1e-4, a_lo=0.01, a_hi=0.998)   # grid_sr_growth.jl の設定


def lev(s):
    """'211' や '11-10-2' のような名前 -> (n, l, m)。1 桁ずつなら 3 文字。"""
    if "-" in s:
        return tuple(int(x) for x in s.split("-"))
    return (int(s[0]), int(s[1]), int(s[2])) if len(s) == 3 else None


def read_list(path):
    rows = []
    for ln in open(path):
        p = ln.split()
        if len(p) >= 4:
            rows.append(p[:4])
    return rows


def levels_of(rows):
    s = set()
    for r in rows:
        s.update(x for x in r if x not in ("BH", "Inf"))
    return s


def part_count():
    out = {}
    # --- 準位と自己相互作用の過程
    r8 = read_list(os.path.join(SVE0, "load_rate_input_Nmax_8.txt"))
    r15 = read_list(os.path.join(SVE0, "load_rate_input_Nmax_15.txt"))
    L8, L15 = levels_of(r8), levels_of(r15)
    assert all(x in L15 for x in NEW) and not any(x in L8 for x in NEW)
    allowed = L8 | set(NEW)
    k8 = {tuple(r) for r in r8}
    add = [r for r in r15 if tuple(r) not in k8 and all(x in allowed or x in ("BH", "Inf") for x in r)]
    only8 = [r for r in add if not any(x in NEW for x in r)]      # 「15」の一覧にだけある、N_max = 8 の準位どうしの過程
    add = [r for r in add if any(x in NEW for x in r)]
    from collections import Counter
    c8 = Counter(x for r in only8 for x in r[:3])
    lm8 = sorted(x for x in L8 if lev(x) and lev(x)[1] == lev(x)[2])
    out["levels"] = dict(n8=len(L8), n8_lm=len(lm8), new=NEW, list15=len(L15), list15_extra=len(L15 - L8), has_988=("988" in L8))
    out["si"] = dict(n8_channels=len(r8), list15_channels=len(r15), n8_all_in_15=len(k8 - {tuple(r) for r in r15}) == 0, added_channels=len(add),
                     n8_only_extra=len(only8), n8_only_extra_with_988=sum(1 for r in only8 if "988" in r), n8_only_extra_top=c8.most_common(6))
    # --- 重力波の表(Teukolsky)の数と時間の目安
    e44 = json.load(open(os.path.join(OUT, "e44_prod.json")))
    t_tr, t_an = e44["table_secs"]["tr"]["mean"], e44["table_secs"]["ann"]["mean"]
    over = e44["jobs"]["alloc_core_hours"] / (e44["summary"]["tr"]["core_hours"] + e44["summary"]["ann"]["core_hours"])

    def gw(nnew, nlm_new):
        tr = nnew * len(L8) + nnew * (nnew - 1) // 2
        an = nlm_new * len(lm8) + nlm_new * (nlm_new + 1) // 2
        h = (tr * t_tr + an * t_an) / 3600
        return dict(transitions=tr, annihilations=an, tables=tr + an, table_core_hours=h, alloc_core_hours=h * over)

    x15 = L15 - L8
    out["gw_kerr"] = dict(secs_tr=t_tr, secs_ann=t_an, alloc_over_table=over, prod_alloc_core_hours=e44["jobs"]["alloc_core_hours"],
                          seven=gw(len(NEW), len(NEW)), list15=gw(len(x15), sum(1 for x in x15 if lev(x)[1] == lev(x)[2])))
    # --- 配られている超放射の表
    zero = {os.path.basename(f)[11:-4] for f in glob.glob(os.path.join(SVE, "Imag_zeroC_*.dat"))}
    grids = {}
    for f in glob.glob(os.path.join(SVE, "Imag_ergC_pos_*.npz")):
        a = np.load(f)
        grids.setdefault("%dx%d" % a.shape[:2], []).append(os.path.basename(f)[14:-4])
    out["sr_tables"] = dict(levels=len(zero), max_n=max(int(x[0]) for x in zero if len(x) == 3), new_present=[x for x in NEW if x in zero],
                            grids={k: dict(n=len(v), points=int(k.split("x")[0]) * int(k.split("x")[1]), levels=sorted(v) if len(v) <= 6 else None) for k, v in grids.items()})
    # --- 平らな時空の一覧の作り直し
    fl = {}
    for ln in open(os.path.join(WORK, "gw_flat.log")):
        m = re.match(r"N=(\d+) states=(\d+)(?: t=([\d.]+) s\s+lines=(\d+))?", ln)
        if m:
            fl[int(m.group(1))] = dict(states=int(m.group(2)), secs=float(m.group(3)) if m.group(3) else None)
    for N in (5, 6, 7):
        rd = lambda p: {tuple(r[:7]) + tuple(r[8:]): float(r[7]) for r in (ln.split() for ln in open(p) if ln[0] != "#")}   # noqa: E731
        a, b = rd(os.path.join(WORK, "gw_nr_test_Nmax_%d.txt" % N)), rd(os.path.join(SVE, "gw_nr_rates_Nmax_%d.txt" % N))
        fl[N].update(rows=len(a), rows_shipped=len(b), common=len(set(a) & set(b)), max_rel_diff=max(abs(a[k] / b[k] - 1) for k in set(a) & set(b)))
    fl["shipped_lists"] = sorted(int(os.path.basename(f)[17:-4]) for f in glob.glob(os.path.join(SVE, "gw_nr_rates_Nmax_*.txt")))
    out["gw_flat"] = fl
    # --- 超放射の 1 点: 公開コードの呼び出しの値と、このノートの Leaver
    calls = []
    tab = None
    for fn in ("sr_time.log", "sr_conv.log"):
        for ln in open(os.path.join(WORK, fn)):
            m = re.match(r"TABLE 833 alpha=(\S+) a=(\S+) pos=(\S+)", ln)
            if m:
                tab = dict(alpha=float(m.group(1)), a=float(m.group(2)), pos=float(m.group(3)))
            m = re.match(r"RES \((\d+), (\d+), (\d+)\) alpha=(\S+) a=(\S+) wR=(\S+) wI=(\S+) t=(\S+)", ln)
            if m:
                calls.append(dict(asked=[int(m.group(i)) for i in (1, 2, 3)], alpha=float(m.group(4)), a=float(m.group(5)), Np=110, L=8,
                                  wR=float(m.group(6)), wI=float(m.group(7)), secs=float(m.group(8))))
            m = re.match(r"RES 833 Np=(\d+) L=(\d+) wR=(\S+) wI=(\S+) t=(\S+)", ln)
            if m:
                calls.append(dict(asked=[8, 3, 3], alpha=tab["alpha"], a=tab["a"], Np=int(m.group(1)), L=int(m.group(2)),
                                  wR=float(m.group(3)), wI=float(m.group(4)), secs=float(m.group(5)), parallel3=True))

    def lv(n, l, m, al, a):
        g = al * sr.omega_over_mu(al, n, l, m, a)
        return complex(leaver.bound_state_mp(al, a, n, l, m, omega0=g + 0j))

    for c in calls:
        n, l, m = c["asked"]
        cand = {nn: lv(nn, l, m, c["alpha"], c["a"]) for nn in (n - 1, n, n + 1) if nn > l}
        best = min(cand, key=lambda nn: abs(cand[nn].imag / c["wI"] - 1))
        c.update(leaver_asked_wI=cand[n].imag, cheby_over_leaver_asked=c["wI"] / cand[n].imag, matches_n=best,
                 cheby_over_leaver_match=c["wI"] / cand[best].imag, wR_minus_leaver_match=c["wR"] - cand[best].real)
        print("asked %s Np %d L %d | wI %.6e | Leaver(asked) %.6e ratio %.4f | matches n=%d ratio-1 %.1e | %.0f s" % (
            c["asked"], c["Np"], c["L"], c["wI"], c["leaver_asked_wI"], c["cheby_over_leaver_asked"], best, c["cheby_over_leaver_match"] - 1, c["secs"]))
    l833 = lv(8, 3, 3, tab["alpha"], tab["a"])
    out["sr_point"] = dict(alpha=tab["alpha"], a=tab["a"], shipped_over_leaver_833=tab["pos"] / l833.imag, leaver_833_wI=l833.imag, calls=calls)
    # --- 超放射の表を作る回数と時間の目安
    nb = int(np.ceil(np.log2((SR_CALLS["a_hi"] - SR_CALLS["a_lo"]) / SR_CALLS["bisect_tol"])))
    per_level = SR_CALLS["alpha_pts"] * (1 + nb) + SR_CALLS["alpha_pts"] * SR_CALLS["a_pts"]
    t1 = [c["secs"] for c in calls if not c.get("parallel3")]
    t4 = [c["secs"] for c in calls if c["L"] == 4]
    fine = max(v["points"] for v in out["sr_tables"]["grids"].values())
    out["sr_cost"] = dict(bisect_steps=nb, calls_per_level_coarse=per_level, secs_min=min(t1), secs_max=max(t1), secs_L4=t4[0] if t4 else None,
                          core_hours_7_coarse=[len(NEW) * per_level * t / 3600 for t in (min(t1), 900.0, max(t1))],
                          fine_over_coarse_points=dict(grid_60x40=2400 / (SR_CALLS["alpha_pts"] * SR_CALLS["a_pts"]), largest=fine / (SR_CALLS["alpha_pts"] * SR_CALLS["a_pts"])))
    json.dump(out, open(os.path.join(OUT, "e48.json"), "w"), indent=1, default=float)
    for k in ("levels", "si", "gw_kerr", "sr_tables", "gw_flat", "sr_cost"):
        print(k, json.dumps(out[k], default=float))
    print("shipped/Leaver 833 - 1 = %.2e" % (out["sr_point"]["shipped_over_leaver_833"] - 1))


if __name__ == "__main__":
    {"count": part_count}[sys.argv[1]]()
