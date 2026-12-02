"""E43: 重力波の Teukolsky の表を、N_max = 8 の全部の対について作る準備(2026-11-30。ユーザー「Hoffman2 で全部作ろう」)。

公開コード(Witte & Mummery の Axion_SR)の N_max = 8 の重力波の過程の一覧(rate_sve/gw_nr_rates_Nmax_8.txt、106 準位)にある対のうち、
Teukolsky の表(付いてきた表と E40 で作り足した表。Refs/code/gw_kerr_ext)がまだない対を数え、Hoffman2 で作るための一覧を書く。
  count    対の数と、足りない表の数(出力 out/e43.json の count)
  pilot    試しの 20 表の一覧(out/work/e43/pilot.txt): すでにある表の作り直し 4(手順と計算機の確かめ)と、足りない表 16(消滅 8、遷移 8)
  brake    表のない消滅(l != m を含む対)が、小さい準位への抑えとして効くかの確かめ
  fixest   E42 の直した解の上の見積もり(l = m = 3 の列)のまとめ
  pilot2   投入前の確かめの 28 表の一覧(両方が l = m の消滅 10、遷移 18)
  pilot2_eval  投入前の確かめの結果
  prodlist  本番の一覧(足りない遷移の全部、両方が l = m の消滅、確かめ用の重なり 6 対)
  lists    足りない表の全部の一覧(out/work/e43/all_ann.txt、all_tr.txt)
  untabled   表のない消滅の過程が、解の中で雲の減り方にどれだけ効くか(E42 の直した解の上で)
  pilot_eval  Hoffman2 の試しの結果(作り直しの表の比べ、時間、メモリ、使える行の数)
公開コードのコードも表の値も、このリポジトリには写さない。一覧は準位の番号だけである。
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out")
WORK = os.path.join(OUT, "work", "e43")
import e40_kerr_tables as E40  # noqa: E402

NR = os.path.join(HERE, "..", "..", "Refs", "code", "Axion_SR", "src", "rate_sve", "gw_nr_rates_Nmax_8.txt")
FULL = {"tr": 372}


def save_part(key, val):
    path = os.path.join(OUT, "e43.json")
    d = json.load(open(path)) if os.path.exists(path) else {}
    d[key] = val
    json.dump(d, open(path, "w"), indent=1, default=float)


def pairs():
    """一覧にある対。返り値 {"ann": [(a, b)], "tr": [(上, 下)]}(一覧に書いてある向きのまま、重複なし)。"""
    out = {"ann": {}, "tr": {}}
    for ln in open(NR):
        if ln.startswith("#") or not ln.strip():
            continue
        p = ln.split()
        a, b = tuple(map(int, p[1:4])), tuple(map(int, p[4:7]))
        out[p[0]].setdefault(frozenset((a, b)), (a, b))
    return {k: sorted(v.values()) for k, v in out.items()}


def have():
    T = E40.tables(E40.EXT)
    return {"tr": {frozenset((k[1], k[2])) for k in T if k[0] == "tr"}, "ann": {frozenset((k[1], k[2])) for k in T if k[0] != "tr"}}, T


def missing():
    P, (H, _) = pairs(), have()
    return {k: [p for p in P[k] if frozenset(p) not in H[k]] for k in P}


def part_count():
    P, (H, _) = pairs(), have()
    M = missing()
    lev = sorted({s for k in P for p in P[k] for s in p})
    out = dict(levels=len(lev), levels_n_le_8=sum(s[0] <= 8 for s in lev),
               **{k: dict(pairs=len(P[k]), with_table=len(P[k]) - len(M[k]), missing=len(M[k]), missing_lm_both=sum(a[1] == a[2] and b[1] == b[2] for a, b in M[k]),
                          missing_both_n_le_8=sum(a[0] <= 8 and b[0] <= 8 for a, b in M[k])) for k in P})
    save_part("count", out)
    print(json.dumps(out, indent=1))


def line(kind, a, b):
    return "%s %d %d %d %d %d %d" % ((kind,) + tuple(a) + tuple(b))


def part_pilot():
    M = missing()
    _, T = have()
    rng = np.random.default_rng(43)
    redo = [("tr", (5, 3, 3), (3, 2, 2)), ("tr", (7, 3, 3), (3, 2, 2)), ("ann", (3, 2, 2), (4, 3, 3)), ("ann", (2, 1, 1), (3, 2, 2))]
    for kind, a, b in redo:
        assert any(k[0] == kind and frozenset((k[1], k[2])) == frozenset((a, b)) for k in T), (kind, a, b)
    new = [("ann",) + tuple(M["ann"][i]) for i in rng.choice(len(M["ann"]), 8, replace=False)] + [("tr",) + tuple(M["tr"][i]) for i in rng.choice(len(M["tr"]), 8, replace=False)]
    os.makedirs(WORK, exist_ok=True)
    rows = [line(*x) for x in redo + new]
    open(os.path.join(WORK, "pilot.txt"), "w").write("\n".join(rows) + "\n")
    save_part("pilot", dict(redo=[line(*x) for x in redo], new=[line(*x) for x in new]))
    print("\n".join(rows))


def part_brake(name="N8kerr_zfix"):
    """表のない消滅のうち、片方でも l != m の準位を含む対が、小さい準位への「抑え」として効くかの確かめ(part_untabled は育った準位の減りだけを見る)。
    全部の準位について、抑えの率 lambda_a = sum_b rate_ab u_b(平らな時空の式)を tau で積分する(e 倍の回数)。
    (1) 全部の時期、(2) その準位の超放射の率(主要項)が正の時期だけ、(3) 抑えが 1 回を越える準位での、超放射の側の減衰(率 < 0 の時期の積分)との比。
    率どうしの比の最大も残すが、これは臨界のすぐ下(減衰の率が 0 に近い瞬間)で大きくなるので、積分どうしの比で見る。"""
    import e35_wm_points as E35
    import e39_level_growth as G
    import sr
    H, _ = have()
    ann = []
    for ln in open(NR):
        if ln.startswith("ann"):
            q = ln.split()
            ann.append((tuple(map(int, q[1:4])), tuple(map(int, q[4:7])), float(q[7]), int(q[8])))
    res = []
    for pt in E35.points():
        bg = G.background(pt, name)
        modes, u, al, tau, mr, chi = bg["modes"], bg["u"], bg["alpha"], bg["tau"], bg["mr"], bg["chi"]
        idx = {k: i for i, k in enumerate(modes)}
        lam = {}
        for sa, sb, C, pw in ann:
            if frozenset((sa, sb)) in H["ann"] or sa not in idx or sb not in idx or (sa[1] == sa[2] and sb[1] == sb[2]):
                continue
            i, j = idx[sa], idx[sb]
            r = C * al ** pw * mr
            for x, y in (((i, j), (j, i)) if i != j else ((i, i),)):
                lam[x] = lam.get(x, 0.0) + r * u[y] * (2.0 if i == j else 1.0)
        for x, l in lam.items():
            k = modes[x]
            g = sr.gamma_over_mu(al, chi, k[0], k[1], k[2], norm=sr.NORM_N)
            e_all = float(np.trapezoid(l, tau))
            e_pos = float(np.trapezoid(np.where(g > 0, l, 0.0), tau))
            rr = float(np.max(np.where((l > 0) & (g < 0), l / np.maximum(-g, 1e-300), 0.0)))
            res.append(dict(pid=pt["pid"], level=G.label(k), m=k[2], E_all=e_all, E_sr_positive=e_pos, max_rate_over_damping=rr, E_damping=float(np.trapezoid(np.maximum(-g, 0.0), tau))))
    big = [r for r in res if r["E_all"] > 1]
    out = dict(background=name, levels=len(res), brake_above_1=len(big), brake_above_1_by_m={str(m): sum(r["m"] == m for r in big) for m in sorted({r["m"] for r in big})},
               max_E_all=max(r["E_all"] for r in res), max_E_all_at=max(res, key=lambda r: r["E_all"]), max_E_sr_positive=max(r["E_sr_positive"] for r in res),
               max_rate_over_damping_among_above_1=max(r["max_rate_over_damping"] for r in big) if big else None,
               min_damping_over_brake_among_above_1=min(r["E_damping"] / r["E_all"] for r in big) if big else None,
               E_damping_range_among_above_1=[min(r["E_damping"] for r in big), max(r["E_damping"] for r in big)] if big else None)
    save_part("brake", out)
    print(json.dumps(out, indent=1))


def part_fixest():
    """E42 の直した解を背景にした見積もり(out/work/e39_N8kerr_zfix。解が変わった 5 点)から、l = m = 3 の列の、入っている 833 の高さと、除いた準位の線までの残りを集める。"""
    import glob
    rows = []
    for f in sorted(glob.glob(os.path.join(OUT, "work", "e39_N8kerr_zfix", "pid*.json"))):
        r = json.load(open(f))
        val = {v["level"]: v for v in r["validation"]}
        ex = sorted([e for e in r["excluded"] if e["l"] == 3 and e["m"] == 3], key=lambda e: e["margin"])
        srd = [abs(v["L_pred_there"] - v["L_actual_max_linear"]) for v in r["validation"] if v["sr"] > v["gain"] and v["L_actual_max_linear"] >= 20]
        rows.append(dict(pid=r["pid"], piece=r["piece"], alpha=r["alpha"], log10_f=r["log10_f"], L833_actual=val["833"]["L_actual_max_linear"] if "833" in val else None,
                         L833_pred=val["833"]["L_pred_there"] if "833" in val else None, closest=ex[0]["level"], closest_L=ex[0]["L_max"], closest_margin=ex[0]["margin"],
                         second=ex[1]["level"], second_margin=ex[1]["margin"], sr_driven_n=len(srd), sr_driven_max_err=max(srd) if srd else None, grows=r["grows"], near=r["near"]))
    save_part("fixest", rows)
    for r in rows:
        print(r)


def part_pilot2_eval():
    """投入前の確かめ(ジョブ 3632470。1 本に 28 表ならべた。写しは Refs/code/gw_kerr_h2pilot2): 両方が l = m の消滅 10 表の印と使える行、
    1 回目の試し(1 表ずつ、ジョブ 3599403)と同じ遷移 8 表の時間の比と値の一致、全部の表の時間。"""
    import glob
    import re
    P2 = os.path.join(HERE, "..", "..", "Refs", "code", "gw_kerr_h2pilot2")
    P1 = os.path.join(HERE, "..", "..", "Refs", "code", "gw_kerr_h2pilot")
    T2, T1 = E40.tables(P2), E40.tables(P1)
    secs = {}
    for f in glob.glob(os.path.join(P2, "log", "w_*.out")):
        for m in re.finditer(r"^done (\S+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) ([\d.]+) s", open(f).read(), re.M):
            g = m.groups()
            secs[(g[0], frozenset((tuple(map(int, g[1:4])), tuple(map(int, g[4:7])))))] = float(g[7])
    old = json.load(open(os.path.join(OUT, "e43.json")))["pilot_eval"]["rows"]
    old_secs = {r["table"]: r["job_secs"] for r in old}
    rows = []
    for key, path in sorted(T2.items()):
        u = _usable(path)
        name = key[0] + " " + E40.lab(key[1]) + " " + E40.lab(key[2])
        rec = dict(table=name, **u, job_secs=secs.get((key[0], frozenset((key[1], key[2])))), done=(key[0], frozenset((key[1], key[2]))) in secs)
        if key in T1:
            a, sa = E40.read(T1[key]); b, sb = E40.read(path)
            ka = {(round(x[0], 6), round(x[1], 6)): x for x in a}; kb = {(round(x[0], 6), round(x[1], 6)): x for x in b}
            com = sorted(set(ka) & set(kb))
            rec.update(secs_single=old_secs.get(name), max_rel_vs_single=float(max(abs(kb[g][2] / ka[g][2] - 1) for g in com)) if com else None, common=len(com))
        rows.append(rec)
    ann = [r for r in rows if r["table"].startswith("ann")]
    rep = [r for r in rows if r.get("secs_single") and r["job_secs"]]
    trn = [r for r in rows if r["table"].startswith("tr") and r["job_secs"]]
    out = dict(tables=len(rows), finished=int(sum(r["done"] for r in rows)),
               ann=dict(n=len(ann), finished=int(sum(r["done"] for r in ann)), secs=[r["job_secs"] for r in ann], rows_a02=int(sum(r["rows_a02"] for r in ann)), usable_a02=int(sum(r["usable_a02"] for r in ann)),
                        usable_a02_per_table={r["table"]: round(r["usable_a02"] / max(r["rows_a02"], 1), 3) for r in ann}, noisy={r["table"]: r["noisy"] for r in ann}),
               tr_repeat=dict(n=len(rep), packed_over_single=[round(r["job_secs"] / r["secs_single"], 2) for r in rep], max_rel=max([r["max_rel_vs_single"] for r in rep] or [None])),
               tr=dict(n=len(trn), secs_mean=float(np.mean([r["job_secs"] for r in trn])) if trn else None, secs_max=max([r["job_secs"] for r in trn] or [None])), rows=rows)
    save_part("pilot2_eval", out)
    for r in rows:
        print("%-22s rows %3d ok %3d broad %3d noisy %3d | usable a>=0.2 %3d/%3d | %s s%s" % (r["table"], r["rows"], r["ok"], r["broad"], r["noisy"], r["usable_a02"], r["rows_a02"],
              "%.0f" % r["job_secs"] if r["job_secs"] else "running", " (single %.0f s, max rel diff %.1e)" % (r["secs_single"], r["max_rel_vs_single"]) if r.get("secs_single") else ""))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1, default=str))


def part_pilot2():
    """投入前の確かめの一覧(out/work/e43/pilot2.txt、28 表 = 1 本に並べる数): 両方が l = m の消滅 10 対(解に効くと数えた対と、n の大きい対)、
    1 回目の試しと同じ遷移 8 対(並べたときの速さを 1 表ずつのときと比べる)、新しい遷移 10 対。"""
    M = missing()
    P = pairs()
    want = [((5, 3, 3), (4, 3, 3)), ((6, 3, 3), (4, 3, 3)), ((6, 3, 3), (3, 2, 2)), ((7, 3, 3), (3, 2, 2)), ((4, 2, 2), (3, 2, 2)),
            ((8, 3, 3), (4, 3, 3)), ((7, 3, 3), (4, 3, 3)), ((8, 3, 3), (3, 2, 2)), ((6, 4, 4), (4, 3, 3)), ((7, 2, 2), (3, 2, 2))]
    ann = []
    for a, b in want:
        hit = [q for q in M["ann"] if frozenset(q) == frozenset((a, b))]
        assert hit, (a, b)
        ann.append(("ann",) + tuple(hit[0]))
    old = [tuple(x.split()) for x in json.load(open(os.path.join(OUT, "e43.json")))["pilot"]["new"] if x.startswith("tr")]
    old = [("tr", tuple(map(int, x[1:4])), tuple(map(int, x[4:7]))) for x in old]
    rng = np.random.default_rng(44)
    rest = [q for q in M["tr"] if frozenset(q) not in {frozenset((x[1], x[2])) for x in old}]
    new = [("tr",) + tuple(rest[i]) for i in rng.choice(len(rest), 10, replace=False)]
    rows = [line(*x) for x in ann + old + new]
    open(os.path.join(WORK, "pilot2.txt"), "w").write("\n".join(rows) + "\n")
    save_part("pilot2", dict(ann=[line(*x) for x in ann], tr_repeat=[line(*x) for x in old], tr_new=[line(*x) for x in new]))
    print("\n".join(rows))


def part_prodlist():
    """本番の一覧(out/work/e43/prod.txt): 足りない遷移の全部と、足りない消滅のうち両方が l = m の対。手順の確かめ用に、付いてきた表と重なる対を 6 つまぜる
    (遷移 3、消滅 3。無作為)。重い表と軽い表がかたよらないよう、行の順を混ぜる(種は固定)。"""
    M = missing()
    _, T = have()
    T0 = E40.tables(E40.ORIG)
    rng = np.random.default_rng(45)
    tr = [("tr",) + tuple(q) for q in M["tr"]]
    ann = [("ann",) + tuple(q) for q in M["ann"] if q[0][1] == q[0][2] and q[1][1] == q[1][2]]
    o_tr = sorted(k for k in T0 if k[0] == "tr" and max(k[1][0], k[2][0]) <= 8); o_an = sorted(k for k in T0 if k[0] != "tr" and k[1][1] == k[1][2] and k[2][1] == k[2][2] and k[1] != k[2])
    ctrl = [o_tr[i] for i in rng.choice(len(o_tr), 3, replace=False)] + [o_an[i] for i in rng.choice(len(o_an), 3, replace=False)]
    rows = [line(*x) for x in tr + ann + ctrl]
    rows = [rows[i] for i in rng.permutation(len(rows))]
    os.makedirs(WORK, exist_ok=True)
    open(os.path.join(WORK, "prod.txt"), "w").write("\n".join(rows) + "\n")
    out = dict(tr=len(tr), ann_lm=len(ann), control=[line(*x) for x in ctrl], lines=len(rows))
    save_part("prodlist", out)
    print(json.dumps(out, indent=1))


def part_lists():
    M = missing()
    os.makedirs(WORK, exist_ok=True)
    for k in M:
        open(os.path.join(WORK, "all_%s.txt" % k), "w").write("\n".join(line(k, a, b) for a, b in M[k]) + "\n")
        print(k, len(M[k]))


def _usable(path):
    """表の行の印と、公開コードが読むときに使う行(ok・broad と、noisy のうち |chk| <= 0.05)の数。alpha >= 0.2 の行についても数える。"""
    n = dict(rows=0, ok=0, broad=0, noisy=0, fail=0, usable=0, rows_a02=0, usable_a02=0, secs=0.0)
    for ln in open(path):
        if ln.startswith("#") or not ln.strip():
            continue
        c = ln.split()
        st = c[13].split(":")[0]
        try:
            chk = float(c[14])
        except (ValueError, IndexError):
            chk = float("nan")
        use = st in ("ok", "broad") or (st == "noisy" and abs(chk) <= 0.05)
        n["rows"] += 1; n[st if st in n else "fail"] += 1; n["usable"] += use; n["secs"] += float(c[12])
        if float(c[0]) >= 0.2:
            n["rows_a02"] += 1; n["usable_a02"] += use
    return n


def part_pilot_eval():
    """Hoffman2 の試し(ジョブ 3599403、表と記録を Refs/code/gw_kerr_h2pilot に写したもの)。作り直しの 4 表をすでにある表と比べ、時間・メモリ・印を集める。"""
    import glob
    import re
    PIL = os.path.join(HERE, "..", "..", "Refs", "code", "gw_kerr_h2pilot")
    T0, T1 = E40.tables(E40.EXT), E40.tables(PIL)
    runs = {}
    for f in glob.glob(os.path.join(PIL, "log", "*.out")):
        t = open(f).read()
        m = re.search(r"^done (\S+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) ([\d.]+) s", t, re.M)
        cpu = re.search(r"on n\d+ \((.*?)\) start", t)
        mem = re.search(r"peak memory \(cgroup\): (\d+)", t)
        if m:
            g = m.groups()
            runs[(g[0], tuple(map(int, g[1:4])), tuple(map(int, g[4:7])))] = dict(secs=float(g[7]), cpu=cpu.group(1) if cpu else None, mem_gb=int(mem.group(1)) / 2**30 if mem else None)
    rows, repro = [], []
    for key, path in sorted(T1.items()):
        u = _usable(path)
        r = runs.get(key) or runs.get((key[0], key[2], key[1])) or {}
        rec = dict(table=key[0] + " " + E40.lab(key[1]) + " " + E40.lab(key[2]), redo=key in T0, **u, job_secs=r.get("secs"), cpu=r.get("cpu"), mem_gb=r.get("mem_gb"))
        rows.append(rec)
        if key in T0:
            a, sa = E40.read(T0[key]); b, sb = E40.read(path)
            ka = {(round(x[0], 6), round(x[1], 6)): (x, s) for x, s in zip(a, sa)}
            kb = {(round(x[0], 6), round(x[1], 6)): (x, s) for x, s in zip(b, sb)}
            com = sorted(set(ka) & set(kb))
            good = [g for g in com if ka[g][1] in ("ok", "broad") and kb[g][1] in ("ok", "broad")]
            rel = np.array([abs(kb[g][0][2] / ka[g][0][2] - 1.0) for g in good])
            repro.append(dict(table=rec["table"], points_old=len(ka), points_new=len(kb), common=len(com), same_status=int(sum(ka[g][1] == kb[g][1] for g in com)), compared=len(good),
                              max_rel=float(rel.max()) if len(rel) else None, median_rel=float(np.median(rel)) if len(rel) else None))
    def agg(kind):
        v = [r for r in rows if r["table"].startswith(kind) and not r["redo"]]
        js = np.array([r["job_secs"] for r in v])
        return dict(n=len(v), secs_mean=float(js.mean()), secs_min=float(js.min()), secs_max=float(js.max()), mem_gb_max=float(max(r["mem_gb"] for r in v)),
                    rows=int(sum(r["rows"] for r in v)), usable=int(sum(r["usable"] for r in v)), rows_a02=int(sum(r["rows_a02"] for r in v)), usable_a02=int(sum(r["usable_a02"] for r in v)),
                    usable_a02_per_table=[round(r["usable_a02"] / max(r["rows_a02"], 1), 2) for r in v])
    M = missing()
    A, Tn = agg("ann"), agg("tr")
    out = dict(tables=len(rows), repro=repro, new_ann=A, new_tr=Tn, mem_gb_max=float(max(r["mem_gb"] for r in rows)), cpus=sorted({r["cpu"] for r in rows}),
               estimate_core_hours=dict(ann=len(M["ann"]) * A["secs_mean"] / 3600, tr=len(M["tr"]) * Tn["secs_mean"] / 3600), rows=rows)
    save_part("pilot_eval", out)
    for r in rows:
        print("%-22s %s rows %3d ok %3d broad %3d noisy %3d fail %2d | usable %3d (alpha>=0.2: %3d/%3d) | %6.0f s %.1f GB %s" % (r["table"], "redo" if r["redo"] else "new ", r["rows"], r["ok"], r["broad"], r["noisy"], r["fail"], r["usable"], r["usable_a02"], r["rows_a02"], r["job_secs"] or -1, r["mem_gb"] or -1, (r["cpu"] or "")[-22:]))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


def part_untabled(name="N8kerr_zfix"):
    """表のない消滅の過程が、雲の減り方にどれだけ効くかを、解(E42 の直した解)の上で数える。
    公開コードの式: du_a/dtau = -rate u_a u_b(a = b なら -2 rate u_a^2)、rate = C alpha^p(平らな時空の式。一覧 gw_nr_rates_Nmax_8.txt の係数)。
    準位 a ごとに、表のない対による減りの率 lambda_a = sum_b rate_ab u_b を tau で積分した E_a(e 倍の回数)を出す。表のある対の分(平らな時空の式のまま)も並べる。
    対象は、占有の最大が全体の最大の 1e-3 倍以上になる準位。"""
    import e35_wm_points as E35
    import e39_level_growth as G
    H, _ = have()
    ann = []
    for ln in open(NR):
        if ln.startswith("ann"):
            q = ln.split()
            ann.append((tuple(map(int, q[1:4])), tuple(map(int, q[4:7])), float(q[7]), int(q[8])))
    rows = []
    for pt in E35.points():
        bg = G.background(pt, name)
        if bg is None:
            continue
        modes, u, al, tau, mr = bg["modes"], bg["u"], bg["alpha"], bg["tau"], bg["mr"]
        idx = {k: i for i, k in enumerate(modes)}
        big = [i for i in range(len(modes)) if u[i].max() >= 1e-3 * u.max() and u[i].max() > 1e20 * bg["uq"]]
        lam = {i: [np.zeros_like(tau), np.zeros_like(tau), np.zeros_like(tau)] for i in big}          # [表なし, 表あり, 表なしのうち片方でも l != m の対]
        top = {i: {} for i in big}
        for sa, sb, C, pw in ann:
            if sa not in idx or sb not in idx:
                continue
            i, j = idx[sa], idx[sb]
            if i not in lam and j not in lam:
                continue
            r = C * al ** pw * mr
            w = 1 if frozenset((sa, sb)) in H["ann"] else 0
            for x, y in ((i, j), (j, i)) if i != j else ((i, i),):
                if x in lam:
                    term = r * u[y] * (2.0 if i == j else 1.0)
                    lam[x][w] += term
                    if w == 0 and not (sa[1] == sa[2] and sb[1] == sb[2]):
                        lam[x][2] += term
                    if w == 0:
                        top[x][G.label(modes[y])] = float(np.trapezoid(term, tau))
        lev = []
        for i in big:
            e0, e1 = float(np.trapezoid(lam[i][0], tau)), float(np.trapezoid(lam[i][1], tau))
            b = max(top[i].items(), key=lambda kv: kv[1]) if top[i] else ("-", 0.0)
            lev.append(dict(level=G.label(modes[i]), u_max_rel=float(u[i].max() / u.max()), E_untabled=e0, E_untabled_not_lm=float(np.trapezoid(lam[i][2], tau)), E_tabled_flat=e1, top_partner=b[0], top_E=b[1]))
        rows.append(dict(pid=pt["pid"], piece=pt["piece"], alpha=pt["alpha"], log10_f=float(np.log10(pt["f"])),
                         in_region=bool(pt["alpha"] >= E35.R.REGION_A_MIN and pt["f"] >= 10.0 ** E35.R.REGION_LF_MIN), levels=lev))
    allv = [(l["E_untabled"], r["pid"], l["level"], l["top_partner"], l["E_tabled_flat"], r["in_region"]) for r in rows for l in r["levels"]]
    allv.sort(reverse=True)
    out = dict(background=name, points=len(rows), levels=len(allv), max_E_untabled=allv[0][0] if allv else None,
               counts={k: int(sum(v[0] > x for v in allv)) for k, x in (("above_1", 1.0), ("above_0p1", 0.1), ("above_0p01", 0.01), ("above_1e-4", 1e-4))},
               max_E_untabled_not_lm=max(l["E_untabled_not_lm"] for r in rows for l in r["levels"]),
               worst_not_lm=sorted([dict(E=l["E_untabled_not_lm"], pid=r["pid"], level=l["level"]) for r in rows for l in r["levels"]], key=lambda x: -x["E"])[:5],
               worst=[dict(E_untabled=v[0], pid=v[1], level=v[2], top_partner=v[3], E_tabled_flat=v[4], in_region=v[5]) for v in allv[:15]], rows=rows)
    save_part("untabled", out)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    {"count": part_count, "pilot": part_pilot, "lists": part_lists, "pilot_eval": part_pilot_eval, "untabled": part_untabled, "pilot2": part_pilot2, "brake": part_brake, "fixest": part_fixest, "pilot2_eval": part_pilot2_eval, "prodlist": part_prodlist}.get(part, lambda: sys.exit(__doc__))()
