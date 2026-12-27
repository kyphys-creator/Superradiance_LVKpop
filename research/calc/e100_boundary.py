"""E100: 跳びの境目を追う表の作りの、小さな試し(2026-12-26)。alpha の節 1 つ、M 1 つ、f の軸だけ。

  ~/miniforge3/bin/python3 e100_boundary.py next        まだ解いていない点のジョブを out/work/e100_bnd/jobs/r<N>/ に書き、「N 点の数」を出す(0 点なら終わり)
  zsh e100_boundary.sh <N> <1 点の上限の秒>             解く(5 本ずつ)
  zsh e100_boundary_all.sh <1 点の上限の秒>             next と解くのを、点がなくなるまでくり返す
  ~/miniforge3/bin/python3 e100_boundary.py analyze     out/e100_boundary.json・.pdf・.png
  ~/miniforge3/bin/python3 e100_boundary.py scanplan    細かい走査のジョブを jobs/r90 に書く(解くのは zsh e100_boundary.sh 90 <秒>)
  ~/miniforge3/bin/python3 e100_boundary.py scan        走査を読んで out/e100_scan.json

設定: alpha = 0.18600(表の節)、M = 30 Msun、生まれたスピン 6 通り(どれも 211 の臨界スピン 0.651 より上)。解き方は表と同じ(公開コード、元の解き方)。
1. 節: log10 f = 13.5〜19.0 を 0.25 刻み(表の節と同じ)で直接解く。
2. 境目: となりあう 2 点のあいだに跳び(下の規則)があれば中点を解く。幅が 0.25/64 dex になるまでくり返す。
3. 照合の点: 生まれたスピンごとに、log10 f = 13.75〜18.75 から一様に 30 点(種は固定)。境目さがしには使わない。
比べる量: スピンの水準(生まれたスピンから 0.01 まで 240 段)を初めて下回る時刻 mu T の log10。補間はこの量を log10 f について線形に行う(表と同じ考え方)。
跳びの規則: 2 点の差から傾向(その節の区間の前後 2 つずつの区間の傾きの中央値)を引いたものが 0.3 dex を越える水準が 12 以上(240 の 5%)。E97 と同じ考え方。
4. 細かい走査: 生まれたスピン 0.82 と 0.99 で、log10 f = 14.75〜15.0 を 0.25/64 刻み(64 点ずつ)。枝の入れ替わりを数える。
5. analyze は、(iii) 解いた点を全部使う補間(節と二分法の点。境目はまたがない)と、渡した写像(share/chi_sr8)の値と印も、同じ照合の点で比べる。
補間の 2 通り: (i) 節だけ = 節と節のあいだを線形に(いまの表と同じ)。(ii) 境目つき = 境目の両側の点と節で区切り、同じ側の 2 点のあいだだけを線形に。
物差しは渡した写像の約束と同じ: 年齢 300 点で、|ln(T'/T)| <= 0.02 の中の |chi_補間(T) - chi_直接(T')| の最小。
"""
import json
import os
import sys

import numpy as np

import e85_offnode as E85
import reftab8 as R8
import wmtab

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out", "work", "e100_bnd")
ALPHA = float(R8.A_NODES[35])
M = 30.0
MU = ALPHA / (wmtab.GNEW * M)
CHI0S = (0.69, 0.75, 0.82, 0.90, 0.95, 0.99)
NODES = [round(13.5 + 0.25 * i, 2) for i in range(23)]
WMIN = 0.25 / 64
NTEST = 30
NLEV = 240
NPROC = 5
JUMP_DEX, JUMP_N = 0.3, 12
LT_CAP = float(np.log10(R8.TAU_MAX))          # 終わりまで解けて、その水準に届かなかったときに置く値(跳びを見つけるためだけ)
TAUS = E85.TAUS


def tests(c0):
    rng = np.random.default_rng(1000 + int(round(c0 * 100)))
    return [float(x) for x in np.round(rng.uniform(13.75, 18.75, NTEST), 6)]


def rdir(c0, x, kind="f"):
    return os.path.join(OUT, "c%.2f" % c0, "%s%.8f" % (kind, x))


def levels(c0):
    return c0 - (c0 - 0.01) * np.linspace(0.005, 1.0, NLEV)


def curve(c0, x, kind="f"):
    """水準を初めて下回る時刻 mu T の log10。届かない: 終わりまで解けていれば inf、途中で止まった実行なら nan。解けていなければ None。"""
    r = wmtab.read_run(rdir(c0, x, kind))
    if r is None or len(r["t"]) < 5:
        return None
    lt = np.log10(r["t"] * MU)
    chi = np.minimum.accumulate(r["chi"])
    L = levels(c0)
    idx = np.searchsorted(-chi, -L, side="right")            # chi < 水準 となる最初の番号
    out = np.full(NLEV, np.inf if r["success"] else np.nan)
    ok = idx < len(chi)
    i1 = idx[ok]
    i0 = np.maximum(i1 - 1, 0)
    c_a, c_b = chi[i0], chi[i1]
    w = np.where(c_a > c_b, (c_a - L[ok]) / np.where(c_a > c_b, c_a - c_b, 1.0), 1.0)
    out[ok] = np.where(i1 == 0, lt[0], lt[i0] + np.clip(w, 0, 1) * (lt[i1] - lt[i0]))
    return out


def chi_of(c0, lt, logtau):
    """水準の時刻から chi(T) を作る。水準が nan(分からない)になる年齢から先は nan。"""
    L = levels(c0)
    lt = np.array(lt, float)
    known = ~np.isnan(lt)
    first_nan = int(np.argmin(known)) if not known.all() else NLEV
    fin = np.isfinite(lt[:first_nan])
    x = np.maximum.accumulate(lt[:first_nan][fin]) + 1e-10 * np.arange(fin.sum())
    y = L[:first_nan][fin]
    if len(x) == 0:
        c = np.full(len(logtau), c0)
    else:
        c = np.interp(logtau, np.r_[x[0] - 1e-6, x], np.r_[c0, y])
        c = np.where(logtau < x[0], c0, c)
    if first_nan < NLEV:                                      # 分からない水準より後の年齢は判定しない
        t_unknown = x[-1] if len(x) else -np.inf
        c = np.where(logtau > t_unknown, np.nan, c)
    return c


def lin(xa, la, xb, lb, x):
    w = (x - xa) / (xb - xa)
    with np.errstate(invalid="ignore"):
        v = (1 - w) * la + w * lb                             # inf と有限 -> inf(届かない)、nan -> nan
    return np.where(np.isinf(la) | np.isinf(lb), np.where(np.isnan(la) | np.isnan(lb), np.nan, np.inf), v)


def capped(l):
    return np.where(np.isinf(l), LT_CAP, l)


def trends(node_curves):
    """節の区間ごとの傾向の傾き(前後 2 つずつの区間の傾きの中央値)。"""
    xs = sorted(node_curves)
    sl = [(capped(node_curves[xs[i + 1]]) - capped(node_curves[xs[i]])) / (xs[i + 1] - xs[i]) for i in range(len(xs) - 1)]
    out = {}
    for i in range(len(sl)):
        nb = [sl[k] for k in (i - 2, i - 1, i + 1, i + 2) if 0 <= k < len(sl)]
        with np.errstate(all="ignore"):
            out[(xs[i], xs[i + 1])] = np.nan_to_num(np.nanmedian(np.stack(nb), axis=0), nan=0.0)
    return out


def is_jump(xa, la, xb, lb, slope):
    d = capped(lb) - capped(la) - slope * (xb - xa)
    big = np.abs(np.nan_to_num(d, nan=0.0)) > JUMP_DEX
    return int(big.sum()) >= JUMP_N, d, big


def state(c0):
    """解けた点(節と中点)、節の区間ごとの傾向、跳びのある区間。"""
    att = attempted()
    pts = {}
    d = os.path.join(OUT, "c%.2f" % c0)
    names = [n for n in (os.listdir(d) if os.path.isdir(d) else []) if n.startswith("f")]
    for n in names:
        x = float(n[1:])
        cv = curve(c0, x)
        if cv is not None:
            pts[x] = cv
    nodes = {x: pts[x] for x in NODES if x in pts}
    tr = trends(nodes) if len(nodes) >= 4 else {}
    xs = sorted(pts)
    jumps = []
    for a, b in zip(xs[:-1], xs[1:]):
        cell = next((k for k in tr if k[0] <= a and b <= k[1]), None)
        if cell is None:
            continue
        j, dd, big = is_jump(a, pts[a], b, pts[b], tr[cell])
        if j:
            jumps.append(dict(a=a, b=b, cell=cell, med=float(np.median(dd[big])), n=int(big.sum()), lev=[float(levels(c0)[np.flatnonzero(big)[0]]), float(levels(c0)[np.flatnonzero(big)[-1]])]))
    return pts, tr, jumps, att


def attempted():
    p = os.path.join(OUT, "attempted.json")
    return set(json.load(open(p))) if os.path.exists(p) else set()


def nxt():
    os.makedirs(OUT, exist_ok=True)
    att = attempted()
    want = []
    for c0 in CHI0S:
        for x in NODES:
            want.append((c0, x, "f"))
        for x in tests(c0):
            want.append((c0, x, "t"))
    todo = [w for w in want if rdir(*w) not in att]
    if not todo:                                              # 節が全部済んでから境目をさがす
        for c0 in CHI0S:
            pts, tr, jumps, _ = state(c0)
            for j in jumps:
                if j["b"] - j["a"] > WMIN * 1.01:
                    todo.append((c0, round(0.5 * (j["a"] + j["b"]), 8), "f"))
        todo = [w for w in todo if rdir(*w) not in att]
    if not todo:
        print(0)
        return
    rd = 1 + max([int(n[1:]) for n in os.listdir(os.path.join(OUT, "jobs"))] if os.path.isdir(os.path.join(OUT, "jobs")) else [0])
    d = os.path.join(OUT, "jobs", "r%d" % rd)
    os.makedirs(d)
    for i in range(NPROC):
        with open(os.path.join(d, "jobs_%d.tsv" % i), "w") as fh:
            for w in todo[i::NPROC]:
                fh.write("\t".join(E85.args_of(M, w[0], ALPHA, 10.0 ** w[1], rdir(*w))) + "\n")
    json.dump(sorted(att | {rdir(*w) for w in todo}), open(os.path.join(OUT, "attempted.json"), "w"))
    print(rd, len(todo))


def err_of(c0, lt_model, lt_direct):
    lg = np.log10(TAUS)
    cm = chi_of(c0, lt_model, lg)
    best = np.full(len(lg), np.inf)
    for s in np.linspace(-0.02, 0.02, 9) / np.log(10.0):
        cd = chi_of(c0, lt_direct, lg + s)
        with np.errstate(invalid="ignore"):
            best = np.fmin(best, np.abs(cm - cd))
    ok = np.isfinite(best) & ~np.isnan(cm)
    return (float(best[ok].max()) if ok.any() else None), int(ok.sum())


def analyze():
    import importlib.util
    global MAP
    sd = os.path.join(HERE, "..", "..", "share", "chi_sr8")
    spec = importlib.util.spec_from_file_location("chi_sr8_ship", os.path.join(sd, "chi_sr8.py")); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    MAP = mod.ChiSR8(os.path.join(sd, "chi_sr8_tables.npz"))
    rep = dict(alpha=ALPHA, M=M, mu_eV=MU, chi0=list(CHI0S), min_width_dex=WMIN, per_chi0=[], tests=[])
    allb = {}
    for c0 in CHI0S:
        pts, tr, jumps, att = state(c0)
        done = [j for j in jumps if j["b"] - j["a"] <= WMIN * 1.01]
        open_ = [j for j in jumps if j["b"] - j["a"] > WMIN * 1.01]
        nd = [x for x in NODES if x in pts]
        nfail = sum(1 for p in att if os.sep + "c%.2f" % c0 + os.sep in p and wmtab.read_run(p) is None)
        ncap = sum(1 for x in pts if np.isnan(pts[x]).any())
        cells = sorted({j["cell"] for j in done})
        rep["per_chi0"].append(dict(chi0=c0, nodes_solved=len(nd), points_solved=len(pts), not_solved=nfail, stopped_early=ncap, boundaries=[dict(log10f=[j["a"], j["b"]], median_dex=j["med"], levels=j["n"], chi_range=j["lev"]) for j in done],
                                    unresolved=[[j["a"], j["b"]] for j in open_], node_cells_with_boundary=len(cells), boundaries_per_cell_max=max([sum(1 for j in done if j["cell"] == c) for c in cells] or [0])))
        allb[c0] = done
        print("chi0 %.2f  nodes %d  points %d  failed %d  capped %d  boundaries %d  open %d" % (c0, len(nd), len(pts), nfail, ncap, len(done), len(open_)))
        for j in done:
            print("    %.5f  %+.2f dex  %d levels  chi %.3f-%.3f" % (0.5 * (j["a"] + j["b"]), j["med"], j["n"], j["lev"][1], j["lev"][0]))
        # 照合
        for x in tests(c0):
            cv = curve(c0, x, "t")
            if cv is None:
                rep["tests"].append(dict(chi0=c0, log10f=x, status="not solved"))
                continue
            lo = max([n for n in nd if n <= x], default=None)
            hi = min([n for n in nd if n > x], default=None)
            if lo is None or hi is None or round(hi - lo, 6) != 0.25:
                rep["tests"].append(dict(chi0=c0, log10f=x, status="node missing"))
                continue
            e_plain, n_plain = err_of(c0, lin(lo, pts[lo], hi, pts[hi], x), cv)
            inb = [j for j in done if lo <= j["a"] and j["b"] <= hi]
            inside = any(j["a"] < x < j["b"] for j in inb)
            left = max([lo] + [j["b"] for j in inb if j["b"] <= x])
            right = min([hi] + [j["a"] for j in inb if j["a"] >= x])
            if inside:
                e_bnd, n_bnd = None, 0
            elif left == right:
                e_bnd, n_bnd = err_of(c0, pts[left], cv)
            else:
                e_bnd, n_bnd = err_of(c0, lin(left, pts[left], right, pts[right], x), cv)
            xs_all = sorted(pts)
            l2 = max([p for p in xs_all if p <= x]); r2 = min([p for p in xs_all if p >= x])
            if inside:
                e_all = None
            elif l2 == r2:
                e_all, _ = err_of(c0, pts[l2], cv)
            else:
                e_all, _ = err_of(c0, lin(l2, pts[l2], r2, pts[r2], x), cv)
            lg = np.log10(TAUS)
            cm, reg = MAP(np.full(len(TAUS), M), np.full(len(TAUS), c0), TAUS / MU, np.full(len(TAUS), MU), np.full(len(TAUS), 10.0 ** x))
            best = np.full(len(lg), np.inf)
            for s_ in np.linspace(-0.02, 0.02, 9) / np.log(10.0):
                with np.errstate(invalid="ignore"):
                    best = np.fmin(best, np.abs(cm - chi_of(c0, cv, lg + s_)))
            v = np.isin(reg, (0, 1)) & np.isfinite(best)
            moved = chi_of(c0, cv, lg) < c0 - 0.02                 # 直接の解でスピンが 0.02 以上下がった年齢
            mp = dict(valid=int(v.sum()), flag5=int((reg == 5).sum()), flag3=int((reg == 3).sum()), err_valid=float(best[v].max()) if v.any() else None,
                      moved=int(np.nansum(moved)), moved_flagged=int(np.nansum(moved & ~np.isin(reg, (0, 1)))))
            rep["tests"].append(dict(chi0=c0, log10f=x, status="ok", err_all_points=e_all, map=mp, cell_has_boundary=bool(inb), cell_unresolved=any(lo <= j["a"] and j["b"] <= hi for j in open_), in_bracket=inside,
                                     stopped_early=bool(np.isnan(cv).any()), err_nodes_only=e_plain, err_with_boundaries=e_bnd, ages=n_plain, segment=[left, right]))
    for t in rep["tests"]:
        if t["status"] == "ok" and t["err_all_points"] is None:
            t["err_with_boundaries"] = None
    T = [t for t in rep["tests"] if t["status"] == "ok" and t["err_nodes_only"] is not None and t["err_with_boundaries"] is not None]

    def summ(rows):
        if not rows:
            return None
        a = np.array([r["err_nodes_only"] for r in rows]); b = np.array([r["err_with_boundaries"] for r in rows])
        c = np.array([r["err_all_points"] for r in rows])
        mv = sum(r["map"]["moved"] for r in rows); mf = sum(r["map"]["moved_flagged"] for r in rows)
        ev = [r["map"]["err_valid"] for r in rows if r["map"]["err_valid"] is not None]
        extra = dict(all_points=dict(max=float(c.max()), median=float(np.median(c)), over_0p03=int((c > 0.03).sum()), over_0p01=int((c > 0.01).sum())),
                     shipped_map=dict(ages_moved=mv, ages_moved_flagged=mf, share_flagged=mf / mv if mv else None, max_err_valid=max(ev) if ev else None, points_valid_over_0p03=int(sum(e > 0.03 for e in ev)),
                                      points_any_flag=int(sum(1 for r in rows if r["map"]["flag5"] + r["map"]["flag3"] > 0))))
        return dict(points=len(rows), **extra, nodes_only=dict(max=float(a.max()), median=float(np.median(a)), over_0p03=int((a > 0.03).sum()), over_0p01=int((a > 0.01).sum())),
                    with_boundaries=dict(max=float(b.max()), median=float(np.median(b)), over_0p03=int((b > 0.03).sum()), over_0p01=int((b > 0.01).sum())))
    rep["summary"] = dict(all=summ(T), cells_with_boundary=summ([t for t in T if t["cell_has_boundary"]]), cells_without_boundary=summ([t for t in T if not t["cell_has_boundary"]]),
                          tests_total=len(rep["tests"]), tests_not_usable=len(rep["tests"]) - len(T))
    FR = [(13.75, 14.75), (14.75, 15.5), (15.5, 17.0), (17.0, 18.0), (18.0, 18.75)]
    rep["summary"]["by_log10f"] = {"%g-%g" % fr: summ([t for t in T if fr[0] <= t["log10f"] < fr[1]]) for fr in FR}
    for k, v in rep["summary"]["by_log10f"].items():
        if v:
            print(k, v["points"], "over 0.03: nodes", v["nodes_only"]["over_0p03"], "bnd", v["with_boundaries"]["over_0p03"], "all", v["all_points"]["over_0p03"],
                  "| map: points flagged", v["shipped_map"]["points_any_flag"], "share of moved ages flagged %.2f" % (v["shipped_map"]["share_flagged"] or 0), "valid err max", v["shipped_map"]["max_err_valid"])
    rep["summary"]["by_chi0"] = {"%.2f" % c0: summ([t for t in T if t["chi0"] == c0]) for c0 in CHI0S}
    json.dump(rep, open(os.path.join(HERE, "out", "e100_boundary.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in rep["summary"].items() if k != "by_chi0"}, indent=1))
    for k, v in rep["summary"]["by_chi0"].items():
        if v:
            print(k, v["points"], "nodes only: over 0.03", v["nodes_only"]["over_0p03"], "max %.3f" % v["nodes_only"]["max"], "| with boundaries: over 0.03", v["with_boundaries"]["over_0p03"], "max %.3f" % v["with_boundaries"]["max"])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.0, 3.0), constrained_layout=True)
    for c0 in CHI0S:
        ax.plot([0.5 * (j["a"] + j["b"]) for j in allb[c0]], [c0] * len(allb[c0]), "|", ms=9, mew=1.4, color="#08306b")
    ax.set_xlabel(r"$\log_{10} f$ (GeV) of the boundary")
    ax.set_ylabel("natal spin")
    ax.set_xlim(13.5, 19.0)
    if T:
        a = np.array([t["err_nodes_only"] for t in T]); b = np.array([t["err_with_boundaries"] for t in T]); hb = np.array([t["cell_has_boundary"] for t in T])
        fl = 1e-4
        bx.plot(np.maximum(a[~hb], fl), np.maximum(b[~hb], fl), "o", ms=3, mfc="none", color="0.55", label="no boundary in the cell")
        bx.plot(np.maximum(a[hb], fl), np.maximum(b[hb], fl), "s", ms=3.5, color="#08306b", label="boundary in the cell")
        bx.plot([fl, 1], [fl, 1], color="0.7", lw=0.7)
        bx.axhline(0.03, color="0.5", lw=0.7, ls=":"); bx.axvline(0.03, color="0.5", lw=0.7, ls=":")
        bx.set_xscale("log"); bx.set_yscale("log")
        bx.set_xlabel("spin error, nodes only")
        bx.set_ylabel("spin error, with boundaries")
        bx.legend(fontsize=7, frameon=False, loc="upper left")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, "out", "e100_boundary." + ext), dpi=200)


SCAN_C0 = (0.82, 0.99)
SCAN_X = [round(14.75 + WMIN * (i + 0.5), 8) for i in range(64)]


def scanplan():
    d = os.path.join(OUT, "jobs", "r90")
    os.makedirs(d, exist_ok=True)
    todo = [(c0, x, "s") for c0 in SCAN_C0 for x in SCAN_X]
    for i in range(NPROC):
        with open(os.path.join(d, "jobs_%d.tsv" % i), "w") as fh:
            for w in todo[i::NPROC]:
                fh.write("\t".join(E85.args_of(M, w[0], ALPHA, 10.0 ** w[1], rdir(*w))) + "\n")
    print(len(todo))


def scan():
    """log10 f = 14.75〜15.0 で解いた点を全部(節、二分法、照合、走査)並べ、スピン 0.5 を下回る時刻を f^-2 の傾向を除いて 2 つの枝に分ける。"""
    out = {}
    for c0 in SCAN_C0:
        L = levels(c0)
        k = int(np.argmin(np.abs(L - 0.5)))
        rows = []
        bad = 0
        for n in os.listdir(os.path.join(OUT, "c%.2f" % c0)):
            x = float(n[1:])
            if 14.75 <= x <= 15.0:
                cv = curve(c0, x, n[0])
                if cv is not None and np.isfinite(cv[k]):
                    rows.append((x, float(cv[k] + 2 * x)))
                else:
                    bad += 1
        rows.sort()
        xs = np.array([r[0] for r in rows]); v = np.array([r[1] for r in rows])
        fast = v < 0.5 * (v.min() + v.max())
        sw = np.flatnonzero(np.diff(fast.astype(int)) != 0)
        out["%.2f" % c0] = dict(points=len(rows), not_usable=bad, gap_dex=float(v[~fast].mean() - v[fast].mean()), spread_fast=float(v[fast].std()), spread_slow=float(v[~fast].std()), share_fast=float(fast.mean()),
                                switches=int(len(sw)), switch_at=[float(0.5 * (xs[i] + xs[i + 1])) for i in sw], pattern="".join("F" if b else "s" for b in fast))
        print(c0, {a: b for a, b in out["%.2f" % c0].items() if a != "switch_at"})
    json.dump(out, open(os.path.join(HERE, "out", "e100_scan.json"), "w"), indent=1)


if __name__ == "__main__":
    {"next": nxt, "analyze": analyze, "scanplan": scanplan, "scan": scan}[sys.argv[1]]()
