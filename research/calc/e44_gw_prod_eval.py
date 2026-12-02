"""E44: Hoffman2 で作った重力波の Teukolsky の表(本番、ジョブ 3639762。写しは Refs/code/gw_kerr_prod、git に入れない)の確かめ。
  eval : 一覧 out/work/e43/prod.txt の各行に表があるかを見て、行の数と印を数え、確かめ用の 6 表を付いてきた表と比べる。
実行: research/calc から  python3 e44_gw_prod_eval.py eval   出力: out/e44_prod.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out")
import e40_kerr_tables as E40  # noqa: E402
import e43_gw_tables_all as E43  # noqa: E402

ROOT = os.path.join(HERE, "..", "..", "Refs", "code", "gw_kerr_prod")
PROD = os.path.join(ROOT, "tables")


def part_eval():
    want = []
    for ln in open(os.path.join(E43.WORK, "prod.txt")):
        p = ln.split()
        want.append((p[0], tuple(map(int, p[1:4])), tuple(map(int, p[4:7]))))
    T1, T0 = E40.tables(PROD), E40.tables(E40.ORIG)
    def find(k):
        for q in (k, (k[0], k[2], k[1])):
            if q in T1:
                return q
        for q in T1:                                    # 消滅の表は種類の名が違うことがある
            if (q[0] != "tr") == (k[0] != "tr") and {q[1], q[2]} == {k[1], k[2]}:
                return q
        return None
    miss, recs = [], []
    for k in want:
        q = find(k)
        if q is None:
            miss.append(E43.line(*k)); continue
        u = E43._usable(T1[q])
        kind = "tr" if k[0] == "tr" else "ann"
        same_n = kind == "tr" and k[1][0] == k[2][0]
        recs.append(dict(kind=kind, a=k[1], b=k[2], same_n=same_n, **u))
    def agg(v):
        f = lambda key: int(sum(r[key] for r in v))
        fr = np.array([r["usable_a02"] / max(r["rows_a02"], 1) for r in v])
        return dict(tables=len(v), rows=f("rows"), ok=f("ok"), broad=f("broad"), noisy=f("noisy"), fail=f("fail"), usable=f("usable"), rows_a02=f("rows_a02"), usable_a02=f("usable_a02"),
                    tables_all_usable_a02=int((fr == 1).sum()), tables_none_usable_a02=int((fr == 0).sum()), tables_below_half_a02=int((fr < 0.5).sum()),
                    rows_per_table=sorted({r["rows"] for r in v})[:6], core_hours=float(sum(r["secs"] for r in v) / 3600))
    groups = dict(tr=[r for r in recs if r["kind"] == "tr"], tr_same_n=[r for r in recs if r["same_n"]], tr_diff_n=[r for r in recs if r["kind"] == "tr" and not r["same_n"]],
                  ann=[r for r in recs if r["kind"] == "ann"])
    summ = {g: agg(v) for g, v in groups.items()}
    worst = sorted(recs, key=lambda r: r["usable_a02"] / max(r["rows_a02"], 1))[:30]
    worst = [dict(table=r["kind"] + " " + E40.lab(r["a"]) + " " + E40.lab(r["b"]), rows_a02=r["rows_a02"], usable_a02=r["usable_a02"], noisy=r["noisy"], fail=r["fail"]) for r in worst]
    ctrl = []
    for ln in json.load(open(os.path.join(OUT, "e43.json")))["prodlist"]["control"]:
        p = ln.split(); k = (p[0], tuple(map(int, p[1:4])), tuple(map(int, p[4:7])))
        q = find(k)
        k0 = next((x for x in T0 if (x[0] != "tr") == (k[0] != "tr") and {x[1], x[2]} == {k[1], k[2]}), None)
        if q is None or k0 is None:
            ctrl.append(dict(table=ln, found_new=q is not None, found_old=k0 is not None)); continue
        a, sa = E40.read(T0[k0]); b, sb = E40.read(T1[q])
        ka = {(round(x[0], 6), round(x[1], 6)): (x, s) for x, s in zip(a, sa)}
        kb = {(round(x[0], 6), round(x[1], 6)): (x, s) for x, s in zip(b, sb)}
        com = sorted(set(ka) & set(kb))
        good = [g for g in com if ka[g][1] in ("ok", "broad") and kb[g][1] in ("ok", "broad")]
        rel = np.array([abs(kb[g][0][2] / ka[g][0][2] - 1.0) for g in good])
        ctrl.append(dict(table=ln, points_old=len(ka), points_new=len(kb), common=len(com), same_status=int(sum(ka[g][1] == kb[g][1] for g in com)), compared=len(good),
                         max_rel=float(rel.max()) if len(rel) else None, median_rel=float(np.median(rel)) if len(rel) else None))
    # 消滅の表: 大きいほうの n ごと、と alpha の帯ごとの使える行
    by_n = {}
    for r in groups["ann"]:
        d = by_n.setdefault(max(r["a"][0], r["b"][0]), dict(tables=0, rows_a02=0, usable_a02=0))
        d["tables"] += 1; d["rows_a02"] += r["rows_a02"]; d["usable_a02"] += r["usable_a02"]
    for d in by_n.values():
        d["frac"] = d["usable_a02"] / d["rows_a02"]
    bands = [(0.15, 0.2), (0.2, 0.3), (0.3, 0.5), (0.5, 1.0), (1.0, 9.9)]
    def band_count(keys):
        c = {b: [0, 0] for b in bands}
        for q in keys:
            for ln in open(T1[q]):
                if ln.startswith("#") or not ln.strip():
                    continue
                x = ln.split(); st = x[13].split(":")[0]
                try:
                    chk = float(x[14])
                except (ValueError, IndexError):
                    chk = float("nan")
                use = st in ("ok", "broad") or (st == "noisy" and abs(chk) <= 0.05)
                for b in bands:
                    if b[0] <= float(x[0]) < b[1]:
                        c[b][0] += 1; c[b][1] += use
        return {"%.2f-%.2f" % b: dict(rows=v[0], usable=v[1], frac=v[1] / max(v[0], 1)) for b, v in c.items()}
    ann_keys = [find(("ann", r["a"], r["b"])) for r in groups["ann"]]
    ann_band = dict(all=band_count(ann_keys), n_le_8=band_count([q for q in ann_keys if max(q[1][0], q[2][0]) <= 8]))
    # n が同じ準位どうしの遷移: fail の行の alpha
    fa = []
    for r in groups["tr_same_n"]:
        for ln in open(T1[find(("tr", r["a"], r["b"]))]):
            if not ln.startswith("#") and ln.strip() and ln.split()[13].split(":")[0] not in ("ok", "broad", "noisy"):
                fa.append(float(ln.split()[0]))
    fa = np.array(fa)
    same_n_fail = dict(rows=len(fa), below_02=int((fa < 0.2).sum()), at_or_above_02=int((fa >= 0.2).sum()), alpha_max=float(fa.max()))
    # 行の数がほかと違う表
    odd = [dict(table=r["kind"] + " " + E40.lab(r["a"]) + " " + E40.lab(r["b"]), rows=r["rows"]) for r in recs if (r["kind"] == "tr" and r["rows"] != 372) or (r["kind"] == "ann" and r["rows"] not in (180, 216, 228))]
    extra = sorted(os.path.basename(T1[q]) for q in T1 if q not in {find(k) for k in want})
    # ジョブの記録(sacct の写し)
    el, cpu, mem = [], [], []
    for ln in open(os.path.join(ROOT, "sacct.txt")):
        x = ln.strip().split("|")
        if ".batch" in x[0]:
            mem.append(float(x[1].rstrip("K")) / 2**20)
        elif len(x) > 5:
            assert x[1] == "COMPLETED" and x[2] == "0:0", ln
            el.append(float(x[3]) / 3600); cpu.append(float(x[4]) / 3600)
    jobs = dict(tasks=len(el), elapsed_h_min=min(el), elapsed_h_median=float(np.median(el)), elapsed_h_max=max(el), alloc_core_hours=float(sum(cpu)), maxrss_gb_max=max(mem))
    secs = {g: dict(mean=float(np.mean([r["secs"] for r in v])), median=float(np.median([r["secs"] for r in v])), max=float(max(r["secs"] for r in v))) for g, v in groups.items()}
    out = dict(listed=len(want), found=len(recs), missing=miss, files=len(T1), extra_files=extra, summary=summ, ann_by_max_n=by_n, ann_by_alpha=ann_band, same_n_fail=same_n_fail, odd_rows=odd,
               jobs=jobs, table_secs=secs, control=ctrl, worst=worst)
    print(json.dumps(dict(by_n=by_n, ann_band=ann_band, same_n_fail=same_n_fail, odd=odd, extra=extra, jobs=jobs, secs=secs), indent=0, default=float))
    json.dump(out, open(os.path.join(OUT, "e44_prod.json"), "w"), indent=1, default=float)
    print("listed", len(want), "found", len(recs), "missing", len(miss), miss[:10], "files", len(T1))
    for g, s in summ.items():
        print(g, json.dumps(s))
    for c in ctrl:
        print(c)
    for w in worst[:12]:
        print(w)


if __name__ == "__main__":
    {"eval": part_eval}[sys.argv[1]]()
