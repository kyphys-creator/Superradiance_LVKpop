"""E50: n = 9 の l = m の 7 準位(911–977)を足すための、重力波の表づくりの準備(ユーザー「試しから進める」、2026-12-03)。
  lists : 平らな時空の一覧(e50_gw_flat9.jl で作った out/work/e50/gw_nr_rates_Nmax_9.txt)から、N_max = 8 の 106 準位 + 7 準位だけの一覧
          (out/work/e50/gw_nr_rates_Nmax_9lm.txt)を取り出し、足す準位が関わる対のうち Teukolsky の表を作る対の一覧を書く:
          prod.txt(遷移の全部と、両方が l = m の消滅。E43 の本番と同じ決め方)、pilot.txt(試しの 16 表)
          数は out/e50.json の lists
  eval  : Hoffman2 で作った表(試し Refs/code/gw_kerr_n9pilot、本番 Refs/code/gw_kerr_n9prod)が prod.txt の 1,015 対をそろえているか、
          行の数、印、alpha >= 0.2 の使える行(ok・broad、または noisy で |chk| <= 0.05。E43 と同じ決め方)、時間、ジョブの記録(sacct.txt)。
          数は out/e50.json の eval
実行: research/calc から。一覧は準位の番号だけで、公開コードの表の値は書かない(9lm の一覧は公開コードの道具の出力そのものなので git に入れない)。
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
WORK = os.path.join(OUT, "work", "e50")
CODE = os.path.join(HERE, "..", "..", "Refs", "code")
NR8 = os.path.join(CODE, "wm_zerofix", "src", "rate_sve", "gw_nr_rates_Nmax_8.txt")
NR9 = os.path.join(WORK, "gw_nr_rates_Nmax_9.txt")
NEW = [(9, k, k) for k in range(1, 8)]


def save_part(key, val):
    path = os.path.join(OUT, "e50.json")
    d = json.load(open(path)) if os.path.exists(path) else {}
    d[key] = val
    json.dump(d, open(path, "w"), indent=1, default=float)


def rows(path):
    for ln in open(path):
        if ln.startswith("#") or not ln.strip():
            continue
        p = ln.split()
        yield p[0], tuple(map(int, p[1:4])), tuple(map(int, p[4:7])), ln


def line(kind, a, b):
    return "%s %d %d %d %d %d %d" % ((kind,) + tuple(a) + tuple(b))


def part_lists():
    L8 = {s for _, a, b, _ in rows(NR8) for s in (a, b)}
    allowed = L8 | set(NEW)
    keep, pairs = [], {"ann": {}, "tr": {}}
    n9 = 0
    for kind, a, b, ln in rows(NR9):
        n9 += 1
        if a in allowed and b in allowed:
            keep.append(ln)
            if a in NEW or b in NEW:
                pairs[kind].setdefault(frozenset((a, b)), (a, b))
    with open(os.path.join(WORK, "gw_nr_rates_Nmax_9lm.txt"), "w") as f:
        f.write("# GW NR rates: rows of the Nmax=9 list whose levels are in the Nmax=8 list or 911-977\n")
        f.writelines(keep)
    n8 = sum(1 for _ in rows(NR8))
    tr = sorted(pairs["tr"].values())
    ann = sorted(pairs["ann"].values())
    ann_lm = [(a, b) for a, b in ann if a[1] == a[2] and b[1] == b[2]]
    prod = [line("tr", a, b) for a, b in tr] + [line("ann", a, b) for a, b in ann_lm]
    open(os.path.join(WORK, "prod.txt"), "w").write("\n".join(prod) + "\n")
    # 試し: 足す準位ごとに遷移 1 つ(相手はばらばらに)と、933 が関わる大事な対、消滅 5
    rng = np.random.default_rng(50)
    pick = [("tr", (9, 3, 3), (8, 3, 3)), ("tr", (9, 3, 3), (3, 2, 2)), ("tr", (9, 3, 3), (2, 1, 1)), ("tr", (9, 4, 4), (4, 3, 3))]
    pick = [p for p in pick if frozenset(p[1:]) in pairs["tr"]]
    pick = [("tr",) + pairs["tr"][frozenset(p[1:])] for p in pick]
    rest = [p for p in tr if ("tr",) + p not in pick]
    for lv in NEW:
        c = [p for p in rest if lv in p]
        pick.append(("tr",) + c[rng.integers(len(c))])
    pick += [("ann",) + pairs["ann"][frozenset(p)] for p in (((9, 3, 3), (9, 3, 3)), ((9, 1, 1), (9, 1, 1)), ((9, 3, 3), (3, 2, 2)), ((9, 7, 7), (9, 7, 7)), ((9, 4, 4), (8, 8, 8)))
             if frozenset(p) in pairs["ann"]]
    pick = list(dict.fromkeys(pick))
    open(os.path.join(WORK, "pilot.txt"), "w").write("\n".join(line(*p) for p in pick) + "\n")
    out = dict(levels_n8=len(L8), levels_run=len(allowed), flat9_rows=n9, flat9lm_rows=len(keep), flat8_rows=n8, added_rows=len(keep) - n8,
               tr_pairs=len(tr), tr_possible=len(NEW) * len(L8) + len(NEW) * (len(NEW) - 1) // 2, ann_pairs=len(ann), ann_lm_pairs=len(ann_lm),
               prod_tables=len(prod), tr_upper_is_new=sum(a in NEW for a, b in tr), pilot=[line(*p) for p in pick])
    save_part("lists", out)
    print(json.dumps(out, indent=1))


def part_eval():
    import collections
    import glob
    import re
    want = [tuple(ln.split()) for ln in open(os.path.join(WORK, "prod.txt")) if ln.strip()]
    key = lambda k, a, b: (k,) + tuple(sorted([tuple(a), tuple(b)]))   # noqa: E731
    wk = {key(w[0], map(int, w[1:4]), map(int, w[4:7])) for w in want}
    got = {}
    for d in ("gw_kerr_n9pilot", "gw_kerr_n9prod"):
        for f in glob.glob(os.path.join(CODE, d, "tables", "*.dat")):
            m = re.match(r"(ann|tr)_(\d+)-(\d+)-(\d+)_(\d+)-(\d+)-(\d+)\.dat$", os.path.basename(f))
            g = [int(x) for x in m.groups()[1:]]
            k = key(m.group(1), g[:3], g[3:])
            assert k not in got, k
            got[k] = f
    cat = collections.defaultdict(lambda: collections.Counter())
    rowcount = collections.Counter()
    worst = []
    for k, f in got.items():
        R = [ln.split() for ln in open(f) if not ln.startswith("#") and ln.strip()]
        kind = k[0]
        if kind == "tr":
            c = "tr_same_n" if k[1][0] == k[2][0] else "tr_diff_n"
        else:
            c = "ann_same" if k[1] == k[2] else "ann_diff"
        rowcount[(kind, len(R))] += 1
        C = cat[c]
        C["tables"] += 1
        C["secs"] += sum(float(r[12]) for r in R)
        u = n = 0
        for r in R:
            st = r[13].split(":")[0]
            try:
                chk = abs(float(r[14]))
            except ValueError:
                chk = np.inf
            use = st in ("ok", "broad") or (st == "noisy" and chk <= 0.05)
            hi = float(r[0]) >= 0.2
            C["rows"] += 1
            C["st_" + st] += 1
            C["rows_a02"] += hi
            C["usable_a02"] += hi and use
            C["usable_lo"] += (not hi) and use
            n += hi
            u += hi and use
        C["tables_all_usable_a02"] += (u == n)
        C["tables_none_usable_a02"] += (u == 0)
        worst.append((u / max(n, 1), "%s %s %s" % (k[0], "-".join(map(str, k[1])), "-".join(map(str, k[2]))), u, n))
    worst.sort()
    jobs = {}
    for d, jid in (("gw_kerr_n9prod", ("3936448", "3915329")),):
        el = collections.defaultdict(float)
        rss = collections.defaultdict(float)
        for ln in open(os.path.join(CODE, d, "sacct.txt")):
            j, state, e, cpus, mr, node = ln.rstrip("\n").split("|")
            base = j.split("_")[0]
            if "." not in j:
                assert state == "COMPLETED", ln
                h, m_, s_ = [int(x) for x in e.split(":")]
                el[base] += (h + m_ / 60 + s_ / 3600) * int(cpus)
                jobs.setdefault(base, dict(tasks=0, elapsed_h=[]))
                jobs[base]["tasks"] += 1
                jobs[base]["elapsed_h"].append(h + m_ / 60 + s_ / 3600)
            elif j.endswith(".batch") and mr:
                rss[base] = max(rss[base], float(mr.rstrip("K")) / 1024**2)
        for b in jobs:
            e = jobs[b].pop("elapsed_h")
            jobs[b].update(alloc_core_hours=el[b], elapsed_h_min=min(e), elapsed_h_max=max(e), maxrss_gb=rss[b])
    out = dict(wanted=len(wk), found=len(set(got) & wk), missing=sorted(map(str, wk - set(got))), extra=sorted(map(str, set(got) - wk)),
               row_counts={"%s_%d" % k: v for k, v in sorted(rowcount.items())}, by_kind={k: dict(v) for k, v in cat.items()},
               table_core_hours=sum(v["secs"] for v in cat.values()) / 3600, jobs=jobs, worst=worst[:15])
    save_part("eval", out)
    print("wanted %d found %d missing %d extra %d" % (out["wanted"], out["found"], len(out["missing"]), len(out["extra"])))
    print("row counts", out["row_counts"])
    for k, v in sorted(cat.items()):
        print("%-10s tables %4d rows %6d | a>=0.2 usable %6d/%6d = %.3f | all usable %4d none %3d | a<0.2 usable %d/%d | %s | %.0f core-h, mean %.0f s" % (
            k, v["tables"], v["rows"], v["usable_a02"], v["rows_a02"], v["usable_a02"] / v["rows_a02"], v["tables_all_usable_a02"], v["tables_none_usable_a02"],
            v["usable_lo"], v["rows"] - v["rows_a02"], {x[3:]: v[x] for x in v if x.startswith("st_")}, v["secs"] / 3600, v["secs"] / v["tables"]))
    print("table core-h %.0f" % out["table_core_hours"], jobs)
    for w in worst[:8]:
        print("worst", w)


if __name__ == "__main__":
    {"lists": part_lists, "eval": part_eval}[sys.argv[1]]()
