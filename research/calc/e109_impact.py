"""E109: 枝の違いは、BH の年齢で見たスピンをどれだけ変えるか(2026-12-28)。新しく解くのは、質量のスケールの確かめの 4 本だけ。

  ~/miniforge3/bin/python3 e109_impact.py massplan   質量 10・60 Msun の確かめのジョブを out/work/e109_mass/ に書く
  zsh e109_impact.sh <1 点の上限の秒>                解く(4 本)
  ~/miniforge3/bin/python3 e109_impact.py            out/e109_impact.json

使う実行: E100(alpha = 0.186、生まれたスピン 6 通り。節、二分法、照合、細かい走査)と E102(alpha = 0.155〜0.223、生まれたスピン 0.99、16 点の区間)。
どれも M = 30 Msun。log10 f が 0.25/16 dex 以内でとなりあう 2 点が、E100 の規則(水準 240 段のうち 12 以上で 0.3 dex を越える)で跳ぶとき、その 2 点を「枝の組」とする。
組ごとに、同じ年齢でのスピンの差 |chi_a(T) - chi_b(T)| を出す。log10 f >= 16 の組(差の出る年齢が若い境目)は別に数える。
質量: 方程式は alpha と f を決めると mu t だけで書けるので、質量 M の BH の年齢 T は、M = 30 の実行の時刻 T * 30 / M に当たるとする(種と下限だけは質量による。
massplan の 4 本で、枝の値が質量によらないことを確かめる)。
年齢: share/ages の模型(赤方偏移 0.3)の分位点 K = 64 個。1 世代目と 2 世代目の両方。観測のカタログは使わない。質量の分布の重みもかけない。
渡した写像(share/chi_sr8)が、差が 0.03 を越える年齢で値を返すか(印 0・1)も数える。
"""
import json
import os
import sys

import numpy as np

import e100_boundary as E
import e102_branch_extent as E102
import e85_offnode as E85
import wmtab

for d in ("chi_sr8", "ages"):
    sys.path.insert(0, os.path.join(E.HERE, "..", "..", "share", d))

MOUT = os.path.join(E.HERE, "out", "work", "e109_mass")
MCHK = [(M, x) for M in (10.0, 60.0) for x in (14.77929688, 14.78125)]
Z = 0.3
K = 64
MASSES = [10.0, 20.0, 30.0, 40.0, 60.0]
TOL = 0.03
CLOSE = 0.25 / 16 + 1e-9
LT = np.linspace(2.0, 11.0, 1801)                       # log10(年齢 / yr)、M = 30 の実行の時刻
MU_REF = 0.71e-12
FSPLIT = 16.0


def massplan():
    os.makedirs(MOUT, exist_ok=True)
    for i, (M, x) in enumerate(MCHK):
        with open(os.path.join(MOUT, "jobs_%d.tsv" % i), "w") as fh:
            fh.write("\t".join(E85.args_of(M, 0.99, E.ALPHA, 10.0 ** x, os.path.join(MOUT, "M%g" % M, "f%.8f" % x))) + "\n")


def chi_t(d, c0):
    """実行を読む。返すのは (log10 t の格子 LT でのスピン、届いた log10 t、終わりまで解けたか)。届かなかった所は nan。"""
    r = wmtab.read_run(d)
    if r is None or len(r["t"]) < 5:
        return None
    lt = np.log10(r["t"])
    chi = np.minimum.accumulate(r["chi"])
    c = np.interp(LT, lt, chi, left=c0, right=chi[-1])
    if not r["success"]:
        c = np.where(LT > lt[-1], np.nan, c)
    return c, float(lt[-1]), bool(r["success"])


def level_curve(d, c0, mu):
    r = wmtab.read_run(d)
    lt = np.log10(r["t"] * mu)
    chi = np.minimum.accumulate(r["chi"])
    L = E.levels(c0)
    idx = np.searchsorted(-chi, -L, side="right")
    out = np.full(E.NLEV, np.inf if r["success"] else np.nan)
    ok = idx < len(chi)
    i1 = idx[ok]; i0 = np.maximum(i1 - 1, 0)
    ca, cb = chi[i0], chi[i1]
    w = np.where(ca > cb, (ca - L[ok]) / np.where(ca > cb, ca - cb, 1.0), 1.0)
    out[ok] = np.where(i1 == 0, lt[0], lt[i0] + np.clip(w, 0, 1) * (lt[i1] - lt[i0]))
    return out


def datasets():
    """(名前, alpha, 生まれたスピン, [(log10 f, フォルダ)]) の並び。"""
    out = []
    for c0 in E.CHI0S:
        d0 = os.path.join(E.OUT, "c%.2f" % c0)
        pts = {}
        for n in sorted(os.listdir(d0)):
            if n[0] in "fst":
                pts.setdefault(round(float(n[1:]), 8), os.path.join(d0, n))
        out.append(("E100", E.ALPHA, c0, sorted(pts.items())))
    for k, los in E102.CELLS.items():
        pts = [(x, E102.rdir(k, x)) for lo in los for x in E102.xs_of(lo)]
        out.append(("E102", E102.a_of(k), E102.C0, sorted(pts)))
    return out


def main(tables=os.path.join(E.HERE, "..", "..", "share", "chi_sr8", "chi_sr8_tables.npz"), out=os.path.join(E.HERE, "out", "e109_impact.json")):
    """tables と out を渡すと、別の表(E110 の候補)で同じ数え方をする。"""
    from chi_sr8 import ChiSR8
    from ages import AgeModel
    m = ChiSR8(tables)
    am = AgeModel()
    ages = {g: np.asarray(am.nodes(g, np.array([Z]), K=K))[0] for g in (1, 2)}
    res = dict(z=Z, K=K, masses=MASSES, tol=TOL, close_dex=CLOSE, ages_yr={str(g): [float(a[0]), float(np.median(a)), float(a[-1])] for g, a in ages.items()}, sets=[])
    for name, alpha, c0, pts in datasets():
        mu30 = alpha / (wmtab.GNEW * E.M)
        runs = []
        for x, d in pts:
            c = chi_t(d, c0)
            if c is not None:
                runs.append((x, d, c, level_curve(d, c0, mu30)))
        pairs = []
        for (xa, da, ca, la), (xb, db, cb, lb) in zip(runs[:-1], runs[1:]):
            if xb - xa > CLOSE:
                continue
            j, dd, big = E.is_jump(xa, la, xb, lb, 0.0)
            if not j:
                continue
            dchi = np.abs(ca[0] - cb[0])                                   # LT の上。nan は届かなかった所
            ok = np.isfinite(dchi)
            over = ok & (dchi > TOL)
            row = dict(log10f=[xa, xb], jump_dex=float(np.median(dd[big])), max_dchi=float(np.nanmax(dchi)),
                       window_log10T_M30=[float(LT[over][0]), float(LT[over][-1])] if over.any() else None, reached_log10T=float(min(ca[1], cb[1])), by=dict())
            for g, T in ages.items():
                for M in MASSES:
                    lt = np.log10(T * E.M / M)
                    dv = np.interp(lt, LT, dchi)                           # nan は nan のまま
                    known = np.isfinite(dv)
                    aff = known & (dv > TOL)
                    mu = alpha / (wmtab.GNEW * M)
                    mv = [m(M, c0, T, mu, 10.0 ** x) for x in (xa, xb)]
                    regs = [np.asarray(v[1]) for v in mv]
                    val = np.isin(regs[0], (0, 1)) | np.isin(regs[1], (0, 1))
                    near, far = [], []                                     # 写像の値と、2 つの実行のスピンの差(近いほう、遠いほう)。差が TOL を越え、写像が値を返す年齢だけ
                    for (cv, rg), x in zip(mv, (xa, xb)):
                        sel = aff & np.isin(np.asarray(rg), (0, 1))
                        if sel.any():
                            e = np.abs(np.asarray(cv)[sel][None, :] - np.array([np.interp(lt[sel], LT, c[0]) for c in (ca, cb)]))
                            near.append(e.min(axis=0)); far.append(e.max(axis=0))
                    row["by"]["%d_%g" % (g, M)] = dict(known=int(known.sum()), affected=int(aff.sum()), mean_dchi=float(np.nanmean(dv)) if known.any() else None,
                                                       max_dchi=float(np.nanmax(dv)) if known.any() else None, affected_map_valid=int((aff & val).sum()),
                                                       map_valid=int(val.sum()), map_err_near=float(np.max(np.concatenate(near))) if near else None,
                                                       map_err_near_median=float(np.median(np.concatenate(near))) if near else None,
                                                       map_err_far_median=float(np.median(np.concatenate(far))) if far else None)
            pairs.append(row)
        high = [p for p in pairs if p["log10f"][0] >= FSPLIT]               # f の高い側の境目(差の出る年齢が若い)は別に数える
        pairs = [p for p in pairs if p["log10f"][0] < FSPLIT]
        s = dict(source=name, alpha=alpha, chi0=c0, runs=len(runs), pairs=len(pairs), pairs_high_f=[dict(log10f=p["log10f"], max_dchi=p["max_dchi"], window_log10T_M30=p["window_log10T_M30"],
                 affected_ages_max=max(v["affected"] for v in p["by"].values())) for p in high])
        if high:
            print("  high f:", [(round(p["log10f"][0], 3), round(p["max_dchi"], 3), p["window_log10T_M30"], max(v["affected"] for v in p["by"].values())) for p in high])
        if pairs:
            s["log10f_range"] = [min(p["log10f"][0] for p in pairs), max(p["log10f"][1] for p in pairs)]
            s["max_dchi"] = [float(np.min([p["max_dchi"] for p in pairs])), float(np.median([p["max_dchi"] for p in pairs])), float(np.max([p["max_dchi"] for p in pairs]))]
            w = np.array([p["window_log10T_M30"] for p in pairs if p["window_log10T_M30"]])
            s["window_log10T_M30_median"] = [float(np.median(w[:, 0])), float(np.median(w[:, 1]))] if len(w) else None
            s["by"] = {}
            for key in pairs[0]["by"]:
                kn = sum(p["by"][key]["known"] for p in pairs); af = sum(p["by"][key]["affected"] for p in pairs)
                s["by"][key] = dict(known=kn, affected_share=af / kn if kn else None,
                                    mean_dchi=float(np.mean([p["by"][key]["mean_dchi"] for p in pairs if p["by"][key]["mean_dchi"] is not None])) if kn else None,
                                    max_dchi=float(np.max([p["by"][key]["max_dchi"] for p in pairs if p["by"][key]["max_dchi"] is not None])) if kn else None,
                                    affected_map_valid_share=sum(p["by"][key]["affected_map_valid"] for p in pairs) / af if af else None,
                                    map_valid_share=sum(p["by"][key]["map_valid"] for p in pairs) / (K * len(pairs)),
                                    map_err_near_max=max([p["by"][key]["map_err_near"] for p in pairs if p["by"][key]["map_err_near"] is not None], default=None),
                                    map_err_near_median=float(np.median(e)) if (e := [p["by"][key]["map_err_near_median"] for p in pairs if p["by"][key]["map_err_near_median"] is not None]) else None,
                                    map_err_far_median=float(np.median(e)) if (e := [p["by"][key]["map_err_far_median"] for p in pairs if p["by"][key]["map_err_far_median"] is not None]) else None)
            s["pair_list"] = pairs
            print("%s a=%.4f c0=%.2f runs %3d pairs %2d  f %s  max dchi %s  window(M30) %s" % (name, alpha, c0, len(runs), len(pairs), [round(v, 3) for v in s["log10f_range"]],
                                                                                              [round(v, 3) for v in s["max_dchi"]], s["window_log10T_M30_median"]))
            for key, v in s["by"].items():
                print("    gen_M %-5s affected %s mean %s max %s | of affected, map gives a value: %s (map valid overall %.2f)" % (
                    key, None if v["affected_share"] is None else round(v["affected_share"], 3), None if v["mean_dchi"] is None else round(v["mean_dchi"], 3),
                    None if v["max_dchi"] is None else round(v["max_dchi"], 3), None if v["affected_map_valid_share"] is None else round(v["affected_map_valid_share"], 3), v["map_valid_share"]),
                    "" if v["map_err_near_max"] is None else "map vs runs: near max %.3f median %.3f, far median %.3f" % (v["map_err_near_max"], v["map_err_near_median"], v["map_err_far_median"]))
        else:
            print("%s a=%.4f c0=%.2f runs %3d pairs 0" % (name, alpha, c0, len(runs)))
        res["sets"].append(s)
    # 質量のスケールの確かめ: スピン 0.5 を下回る時刻 mu T の log10 + 2 log10 f(E100 の枝の値: 速い枝 約 25.47、遅い枝 約 26.72)
    chk = []
    for M, x in MCHK:
        d = os.path.join(MOUT, "M%g" % M, "f%.8f" % x)
        r = wmtab.read_run(d)
        if r is None:
            chk.append(dict(M=M, log10f=x, v=None)); continue
        chi = np.minimum.accumulate(r["chi"])
        b = np.flatnonzero(chi < 0.5)
        mu = E.ALPHA / (wmtab.GNEW * M)
        v = float(np.log10(r["t"][b[0]] * mu) + 2 * x) if len(b) else None
        c30 = chi_t(E.rdir(0.99, x, "f") if os.path.isdir(E.rdir(0.99, x, "f")) else E.rdir(0.99, x, "s"), 0.99)
        chk.append(dict(M=M, log10f=x, v=v, branch=None if v is None else "fast" if v < 26.1 else "slow", finished=bool(r["success"]), final_chi=float(chi[-1]), final_chi_M30=float(c30[0][-1])))
        print("mass check", chk[-1])
    res["mass_check"] = chk
    # 幾何: 行き来を確かめた alpha の範囲(E102 と E100 の節)に入る質量と mu
    a_lo, a_hi = E102.a_of(12), E102.a_of(16)
    res["geometry"] = dict(alpha_range=[a_lo, a_hi], mass_range_at_mu_ref=[a_lo / (wmtab.GNEW * MU_REF), a_hi / (wmtab.GNEW * MU_REF)], mu_ref=MU_REF,
                           mu_range_by_mass={"%g" % M: [a_lo / (wmtab.GNEW * M), a_hi / (wmtab.GNEW * M)] for M in MASSES}, width_dex_in_mu=float(np.log10(a_hi / a_lo)))
    print(res["geometry"])
    json.dump(res, open(out, "w"), indent=1)
    return res


if __name__ == "__main__":
    massplan() if sys.argv[1:] == ["massplan"] else main()
