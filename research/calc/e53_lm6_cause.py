"""E53: l = m = 6 の列で、占有が列の端の準位にたまる理由(ユーザー「原因を調べる」、2026-12-03)。

E52 の解(N15lm6: N_max = 8 の 106 準位 + 911–977 + 10-6-6 ... 15-6-6)と、その入力(過程の一覧と率の表、超放射の表)を読んで、
  sr      : n-6-6(n = 7 ... 15)の超放射の率の表の比(766 を 1 として)と、水素型の係数 C_nl の比。l = 1・3 の列との比べ
  coef    : 列の準位を育てる過程 433 x 433 -> n66 + BH と、減らす過程 n66 x 544 -> 433 + 無限遠 の率の係数の、n による変わり方
            (比だけ。ほかの列 211 x 211 -> n22 + BH、322 x 322 -> n44 + BH と比べる)
  budget  : 解の途中の時刻で、列の各準位の d ln u/dt を過程ごとに分ける(自己相互作用の過程だけ。公開コードの _scatter_terms! と同じ形
            率 x 占有の積。BH の過程の地平面の因子とスピンの補正は入れていない目安)
  history : 列の中でいちばん大きい準位が入れ替わる時刻
実行: research/calc から `python3 e53_lm6_cause.py`。出力: out/e53.json。公開コードの表の値はリポジトリに写さない(比と、解から計算した量だけ)。
"""
import collections
import json
import os
import sys
from math import factorial

import numpy as np
from scipy.interpolate import RegularGridInterpolator as RGI

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e35_wm_points as E35  # noqa: E402
import e39_level_growth as G  # noqa: E402
import e52_lm6_ladder as E52  # noqa: E402

R = os.path.join(E52.SRC, "rate_sve")
COL = [(n, 6, 6) for n in range(7, 16)]
PIDS = (64, 3777, 2618, 1915, 2744, 2032)
_tab = {}


def key(s):
    return tuple(int(x) for x in s.split("-")) if "-" in s else tuple(int(c) for c in s)


def gam(l4, al):
    """率の表(alpha, 係数)を alpha で内挿。表がない・範囲の外は 0"""
    f = os.path.join(R, "_".join(l4) + "_LvrHc_.dat")
    if f not in _tab:
        _tab[f] = np.atleast_2d(np.loadtxt(f)) if os.path.exists(f) else None
    d = _tab[f]
    if d is None:
        return 0.0
    x, y = d[:, 0], d[:, 1]
    ok = (np.abs(y) > 0) & (np.abs(y) < 1e20)
    if ok.sum() < 2 or not (x[ok][0] <= al <= x[ok][-1]):
        return 0.0
    return float(np.exp(np.interp(np.log(al), np.log(x[ok]), np.log(np.abs(y[ok])))))


def sr_rate(lv, al, a):
    P = np.load(os.path.join(R, "Imag_ergC_pos_%s.npz" % G.label(lv)))
    als, sp = P[:, 0, 0], P[0, :, 1]
    if not (als[0] <= al <= als[-1]):
        return float("nan")
    return float(np.exp(RGI((np.log(als), sp), np.log(np.maximum(P[:, :, 2], 1e-100)))([np.log(al), a])[0]))


def part_sr():
    c = lambda n, l: factorial(n + l) / (n ** (2 * l + 4) * factorial(n - l - 1))                    # noqa: E731
    rows = []
    for al, a in ((0.30, 0.45), (0.35, 0.5), (0.35, 0.7), (0.40, 0.6)):
        r = [sr_rate(k, al, a) for k in COL]
        rows.append(dict(alpha=al, spin=a, ratio_to_766=[x / r[0] for x in r]))
    return dict(levels=[G.label(k) for k in COL], table=rows, hydrogenic_l6=[c(n, 6) / c(7, 6) for n in range(7, 21)],
                hydrogenic_l3=[c(n, 3) / c(4, 3) for n in range(4, 13)], hydrogenic_l1=[c(n, 1) / c(2, 1) for n in range(2, 11)])


def part_coef():
    out = {}
    for al in (0.25, 0.30, 0.35):
        g = [gam(["433", "433", G.label(k), "BH"], al) for k in COL]
        ls = [gam(sorted([G.label(k), "544"], key=lambda s: (len(s), s)) + ["433", "Inf"], al) or gam([G.label(k), "544", "433", "Inf"], al) or gam(["544", G.label(k), "433", "Inf"], al) for k in COL]
        g2 = [gam(["211", "211", "%d22" % n, "BH"], al) for n in range(3, 10)]
        g4 = [gam(["322", "322", "%d44" % n, "BH"], al) for n in range(5, 10)]
        rel = lambda v: [x / v[0] if v[0] else float("nan") for x in v]                              # noqa: E731
        out["%.2f" % al] = dict(gain_433x433_to_n66=rel(g), loss_n66x544_to_433=rel(ls), loss_over_gain=rel([b / a if a else float("nan") for a, b in zip(g, ls)]),
                                gain_211x211_to_n22_n3to9=rel(g2), gain_322x322_to_n44_n5to9=rel(g4))
    return out


def partner(ch):
    """過程の名前から、列の準位でないものを取り出す"""
    x = ch.split()
    return " ".join(y for y in x[:3] if key(y) not in COL) + " " + x[3]


def budget(r, pt, i, L):
    mi = {m: j for j, m in enumerate(r["modes"])}
    al = pt["alpha"] * r["M"][i] / r["M"][0]
    u = {m: float(r["u"][mi[m]][i]) for m in mi}
    rows = {}
    for k in COL:
        nm, gain = G.label(k), collections.Counter()
        for l4 in L:
            if nm not in l4[:3]:
                continue
            lv = [key(x) for x in l4[:3]]
            s = (lv[2] == k) - lv[:2].count(k)
            if s == 0 or any(x not in u for x in lv):
                continue
            g = gam(l4, al)
            if g:
                gain[" ".join(l4)] += s * g * np.prod([u[x] for x in lv]) / u[k]
        srt = sorted(gain.items(), key=lambda x: x[1])
        rows[nm] = dict(u=u[k], net=float(sum(gain.values())), gain=[(a, float(b)) for a, b in srt[::-1][:2] if b > 0], loss=[(a, float(b)) for a, b in srt[:2] if b < 0])
    big = sorted(u, key=lambda m: -u[m])[:5]
    return dict(t_yr=float(r["t"][i]), alpha=float(al), chi=float(r["chi"][i]), largest={G.label(m): u[m] for m in big}, levels=rows)


def part_runs():
    L = [ln.split()[:4] for ln in open(os.path.join(R, E52.RIN)) if len(ln.split()) >= 4]
    pts = {p["pid"]: p for p in E35.points()}
    out = {}
    for pid in PIDS:
        r = G.read_run(E35.run_dir(pts[pid], E52.KIND))
        mi = {m: j for j, m in enumerate(r["modes"])}
        U = np.array([r["u"][mi[k]] for k in COL])
        lead, act = U.argmax(0), U.max(0) > 1e-30
        ch = [j for j in range(1, len(r["t"])) if act[j] and lead[j] != lead[j - 1]]
        i0 = int(np.argmax(act))                                                                         # 列が動き出した時刻
        top = int(U.max(1).argmax())                                                                     # 最大の占有がいちばん大きい準位
        it = int(U[top].argmax())
        first = int(lead[np.argmax(U.max(0) > 1e-3 * U.max())])                                          # 最初に大きくなった準位
        i1 = int(U[first].argmax())
        j1 = i1 + int(np.argmax(U[first][i1:] < 0.1 * U[first][i1]))                                     # それが 1/10 に落ちた時刻
        out[str(pid)] = dict(alpha0=pts[pid]["alpha"], leader_changes=len(ch), first_grown=G.label(COL[first]), t_first_max=float(r["t"][i1]), largest=G.label(COL[top]),
                             t_largest_max=float(r["t"][it]), umax={G.label(k): float(U[j].max()) for j, k in enumerate(COL)}, u433_max=float(r["u"][mi[(4, 3, 3)]].max()),
                             u544_max=float(r["u"][mi[(5, 4, 4)]].max()), budget_start=budget(r, pts[pid], i0, L), budget_after_first=budget(r, pts[pid], j1, L))
        b0, b1 = out[str(pid)]["budget_start"], out[str(pid)]["budget_after_first"]
        print("pid %d a0 %.3f | 列の入れ替わり %d 回 | 最初 %s(t %.3e)、最大 %s(t %.3e)" % (pid, pts[pid]["alpha"], len(ch), G.label(COL[first]), r["t"][i1], G.label(COL[top]), r["t"][it]))
        for tag, b in (("動き出し", b0), ("最初の準位が落ちた後", b1)):
            print("   %s t %.3e chi %.3f | %s" % (tag, b["t_yr"], b["chi"], " ".join("%s %.0e" % kv for kv in b["largest"].items())))
            print("      net d ln u/dt (766 を 1):", " ".join("%s %+.2f" % (k, v["net"] / abs(b["levels"]["766"]["net"])) for k, v in b["levels"].items()))
            print("      いちばん大きい得: %s | 損: %s" % (collections.Counter(v["gain"][0][0] .split()[0] + " x " + v["gain"][0][0].split()[1] for v in b["levels"].values() if v["gain"]).most_common(2),
                                                 collections.Counter(partner(v["loss"][0][0]) for v in b["levels"].values() if v["loss"]).most_common(2)))
    return out


if __name__ == "__main__":
    out = dict(sr=part_sr(), coef=part_coef())
    for al, v in out["coef"].items():
        print("alpha", al)
        for k, x in v.items():
            print("   %-28s" % k, " ".join("%.2f" % y for y in x))
    print("SR 表の比(766 = 1):", [" ".join("%.2f" % y for y in x["ratio_to_766"]) for x in out["sr"]["table"]])
    print("水素型 l=6:", " ".join("%.2f" % y for y in out["sr"]["hydrogenic_l6"]))
    out["runs"] = part_runs()
    json.dump(out, open(os.path.join(HERE, "out", "e53.json"), "w"), indent=1, default=float)
