"""E111: 印 5 の両端は 2 つの枝を挟むか(2026-12-29)。新しく解かない。E109 の枝の組(E100・E102 の実行)を読む。

  ~/miniforge3/bin/python3 e111_bracket.py      out/e111_bracket.json

枝の組(E109 と同じ決め方、log10 f < 16 の 65 組)の 2 点で、渡した写像(share/chi_sr8、E110 の版)の両端を年齢ごとに出し、
2 つの実行のスピンがどちらも両端のあいだにあるかを数える。両端は 2 通り:
  narrow  model.bounds の lo・hi(README で「目安」としているもの)
  wide    README が印 5 に勧める広い幅: min(chi0, 0.85 x 544 の臨界スピン) から chi0 まで
年齢・質量・世代は E109 と同じ(share/ages、z = 0.3、K = 64、質量 5 通り)。カタログの重みはかけない。
"""
import json
import os

import numpy as np

import e100_boundary as E
import e109_impact as I
import wmtab

OUT = os.path.join(E.HERE, "out", "e111_bracket.json")
EPS = (0.0, 0.01, 0.03)


def main():
    from chi_sr8 import ChiSR8
    from ages import AgeModel
    m = ChiSR8(os.path.join(E.HERE, "..", "..", "share", "chi_sr8", "chi_sr8_tables.npz"))
    am = AgeModel()
    ages = {g: np.asarray(am.nodes(g, np.array([I.Z]), K=I.K))[0] for g in (1, 2)}
    sets = []
    tot = None
    for name, alpha, c0, pts in I.datasets():
        mu30 = alpha / (wmtab.GNEW * E.M)
        runs = []
        for x, d in pts:
            c = I.chi_t(d, c0)
            if c is not None:
                runs.append((x, c, I.level_curve(d, c0, mu30)))
        acc = dict(pairs=0, n=0, n5=0, n3=0, n01=0, aff5=0, width=[], gap=[], below=[], above=[], wide_below=[],
                   narrow={str(e): 0 for e in EPS}, narrow_aff={str(e): 0 for e in EPS}, wide=0, wide_aff=0, wide3=0, n3k=0, narrow3=0)
        wlo = float(min(c0, m.LOW_FRAC * m._crit(np.array([alpha]))[3][0]))
        for (xa, ca, la), (xb, cb, lb) in zip(runs[:-1], runs[1:]):
            if xb - xa > I.CLOSE or xa >= I.FSPLIT:
                continue
            if not E.is_jump(xa, la, xb, lb, 0.0)[0]:
                continue
            acc["pairs"] += 1
            for g, T in ages.items():
                for M in I.MASSES:
                    lt = np.log10(T * E.M / M)
                    va, vb = np.interp(lt, I.LT, ca[0]), np.interp(lt, I.LT, cb[0])       # 2 つの実行のスピン(nan は届かなかった所)
                    known = np.isfinite(va) & np.isfinite(vb)
                    vmin, vmax = np.minimum(va, vb), np.maximum(va, vb)
                    aff = known & (vmax - vmin > I.TOL)
                    mu = alpha / (wmtab.GNEW * M)
                    for x in (xa, xb):
                        lo, hi, reg = (np.asarray(v) for v in m.bounds(M, c0, T, mu, 10.0 ** x))
                        acc["n"] += int(known.sum())
                        acc["n01"] += int((known & np.isin(reg, (0, 1))).sum())
                        k3 = known & (reg == 3)
                        acc["n3"] += int(k3.sum())
                        acc["n3k"] += int(k3.sum())
                        acc["narrow3"] += int((k3 & (vmin >= lo - 1e-9) & (vmax <= hi + 1e-9)).sum())
                        acc["wide3"] += int((k3 & (vmin >= wlo - 1e-9) & (vmax <= c0 + 1e-9)).sum())
                        k5 = known & (reg == 5)
                        a5 = aff & (reg == 5)
                        acc["n5"] += int(k5.sum()); acc["aff5"] += int(a5.sum())
                        for e in EPS:
                            inb = (vmin >= lo - e) & (vmax <= hi + e)
                            acc["narrow"][str(e)] += int((k5 & inb).sum())
                            acc["narrow_aff"][str(e)] += int((a5 & inb).sum())
                        inw = (vmin >= wlo - 1e-9) & (vmax <= c0 + 1e-9)
                        acc["wide"] += int((k5 & inw).sum()); acc["wide_aff"] += int((a5 & inw).sum())
                        acc["width"] += list((hi - lo)[a5]); acc["gap"] += list((vmax - vmin)[a5])
                        acc["below"] += list(np.maximum(lo - vmin, 0)[a5]); acc["above"] += list(np.maximum(vmax - hi, 0)[a5])
                        acc["wide_below"] += list((vmin - wlo)[k5])
        s = dict(source=name, alpha=alpha, chi0=c0, wide_lo=wlo, pairs=acc["pairs"], known=acc["n"], regime01=acc["n01"], regime3=acc["n3"], regime5=acc["n5"], affected5=acc["aff5"],
                 narrow_bracket=acc["narrow"], narrow_bracket_affected=acc["narrow_aff"], wide_bracket=acc["wide"], wide_bracket_affected=acc["wide_aff"],
                 regime3_narrow_bracket=acc["narrow3"], regime3_wide_bracket=acc["wide3"])
        if acc["aff5"]:
            q = lambda v: [float(np.median(v)), float(np.max(v))]
            s.update(narrow_width=q(acc["width"]), branch_gap=q(acc["gap"]), miss_below=q(acc["below"]), miss_above=q(acc["above"]))
        if acc["n5"]:
            s["wide_margin_min"] = float(np.min(acc["wide_below"]))
        sets.append(s)
        if acc["pairs"]:
            print("%s a=%.4f c0=%.2f pairs %2d known %6d r01 %5d r3 %5d r5 %6d aff5 %5d | narrow(aff) %s | wide %d/%d aff %d/%d | r3: narrow %d wide %d of %d" % (
                name, alpha, c0, acc["pairs"], acc["n"], acc["n01"], acc["n3"], acc["n5"], acc["aff5"],
                {e: round(v / acc["aff5"], 3) if acc["aff5"] else None for e, v in acc["narrow_aff"].items()}, acc["wide"], acc["n5"], acc["wide_aff"], acc["aff5"],
                acc["narrow3"], acc["wide3"], acc["n3"]))
            if acc["aff5"]:
                print("      narrow width med/max %s  branch gap med/max %s  miss below %s above %s  wide margin min %.3f" % (
                    [round(v, 4) for v in s["narrow_width"]], [round(v, 3) for v in s["branch_gap"]], [round(v, 3) for v in s["miss_below"]], [round(v, 3) for v in s["miss_above"]], s["wide_margin_min"]))
    keys = ("pairs", "known", "regime01", "regime3", "regime5", "affected5", "wide_bracket", "wide_bracket_affected", "regime3_narrow_bracket", "regime3_wide_bracket")
    tot = {k: sum(s[k] for s in sets) for k in keys}
    for k in ("narrow_bracket", "narrow_bracket_affected"):
        tot[k] = {str(e): sum(s[k][str(e)] for s in sets) for e in EPS}
    print("total", tot)
    json.dump(dict(z=I.Z, K=I.K, masses=I.MASSES, tol=I.TOL, eps=EPS, total=tot, sets=sets), open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
