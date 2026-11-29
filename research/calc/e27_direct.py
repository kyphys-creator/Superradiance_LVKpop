"""E27 の確かめ: 窓の走査(e27_window_scan.py、三準位の単体版の表)の要所を、D18 の運動論(8 準位、alpha = 0.119--0.203 は
10 準位)で直接解いて比べる(2026-11-28)。

単体版(E21 の版)は三準位(211・322・544)で、固定点で外の準位が育ちうる点に印 4、alpha > 0.30 の固定点に印 3(値なし)が付く。
走査の結論が頼る点(重い 1 世代目が小さい f で回転を失うか、GW241011 の主星が保つか)が、準位を増やしても変わらないかを見る。
  1G: mu = 0.75e-12 eV、chi0 = 0.7、M = 25・30・40・50・60 Msun、log10 f = 12・12.5・13、年齢 6 Gyr まで
  2G: mu = 0.75e-12 eV、M = 19.6 Msun、chi0 = 0.78、log10 f = 12・12.5・13、年齢 1 Gyr まで
  追加(軽い 1 世代目と、生まれたスピン 0.72 の 2 世代目): 1G の M = 10・15・17・20 Msun を log10 f = 12.5・13 で、2G の chi0 = 0.72 を
  log10 f = 12.5 で。運動論と表で、目標のスピン(2G は 0.69、1G は 211 の臨界 + 0.05)に届く時刻の比を出す(準平衡では
  スピンは f^2 T でしか入らないので、時刻の比 s は f の比 sqrt(s) にあたる)。
解いた点は out/e27_direct.json に残し、次に走らせるときは解いていない点だけを解く。
  half(第 2 引数): 質量が約半分のボソン mu = 0.40e-12 eV の窓(e27_window_scan.py の目標 obs で見つかったもの)の確かめ。
  1G の M = 10・15・20・30・40・50・60 Msun と 2G(chi0 = 0.72・0.78)を log10 f = 12.5・13 で解く。出力は out/e27_direct_half.json。
  FS(査読で加えた): ほかの高スピンの事象の代わりに、41 Msun・生まれたスピン 0.95 の BH(E26 の GW190517 の主星は 41 Msun、
  スピン 0.91、90% 区間の下端 0.67)が 0.67 を下回る時刻。年齢は 1 Gyr まで。
解き方は表と同じ kinn.evolveN_checked(計算の上限 CAP 回、平均の確かめつき)。有効な年齢(n_valid)までの値だけを使う。
出力: out/e27_direct.json
実行: cd research && ~/miniforge3/bin/python3 calc/e27_direct.py [並列数] [half]
"""
import json
import os
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "share", "chi_sr"))
MU = 0.75e-12
CAP = 4000000
AGES_1G = np.geomspace(1e6, 6e9, 40)
AGES_2G = np.geomspace(1e5, 1e9, 40)
POINTS = [("1G", M, 0.7, lf) for M in (25.0, 30.0, 40.0, 50.0, 60.0) for lf in (12.0, 12.5, 13.0)] + \
         [("2G", 19.6, 0.78, lf) for lf in (12.0, 12.5, 13.0)] + \
         [("1G", M, 0.7, lf) for M in (10.0, 15.0, 17.0, 20.0) for lf in (12.5, 13.0)] + [("2G", 19.6, 0.72, 12.5)] + \
         [("1G", M, 0.7, lf) for M in (20.0, 25.0) for lf in (13.5, 14.0)] + [("2G", 19.6, 0.78, 13.5)] + \
         [("FS", 41.0, 0.95, 12.5)]                                                                        # 少し大きい f、高スピンの事象
FS_KEEP = 0.67


POINTS_HALF = [("1G", M, 0.7, lf) for M in (10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0) for lf in (12.5, 13.0)] + \
              [("2G", 19.6, c0, lf) for c0 in (0.72, 0.78) for lf in (12.5, 13.0)] + [("FS", 41.0, 0.95, lf) for lf in (12.5, 13.0)]
SETS = {"main": (0.75e-12, POINTS, "e27_direct.json"), "half": (0.40e-12, POINTS_HALF, "e27_direct_half.json")}


def _cross(t, c, thr):
    """スピンが thr を下回る時刻(対数で線形補間)。下回らなければ None。"""
    c = np.asarray(c, float)
    t = np.asarray(t, float)[:len(c)]
    i = np.flatnonzero(c < thr)
    if len(i) == 0:
        return None
    i = int(i[0])
    if i == 0:                                               # 最初の年齢より前に下回っている: 時刻は決まらない
        return None
    return float(np.exp(np.interp(thr, [c[i], c[i - 1]], [np.log(t[i]), np.log(t[i - 1])])))


def solve(pt):
    warnings.simplefilter("ignore")
    import kinn
    import reftab8 as R
    import sr
    gen, M, chi0, lf = pt
    a = float(sr.alpha_of(M, MU))
    levels = 10 if 0.119 <= a <= 0.203 else 8
    t = AGES_1G if gen == "1G" else AGES_2G
    t0 = time.time()
    try:
        b = kinn.evolveN_checked(R._system(levels), M, chi0, MU, 10.0 ** lf, float(t[-1]), t, max_nfev=CAP)
        nv = int(b.n_valid)
        chi = kinn.chi_of(b)[:nv]
        out = dict(n_valid=nv, reason=b.reason, chi=[round(float(x), 4) for x in chi], runs=b.runs)
    except Exception as e:                                   # 解法が落ちても、ほかの点は続ける
        out = dict(n_valid=0, reason="error: " + repr(e)[:200], chi=[], runs=[])
    out.update(gen=gen, M=M, chi0=chi0, log10_f=lf, alpha=round(a, 4), levels=levels, secs=round(time.time() - t0, 1),
               ages_yr=[float(x) for x in t])
    return out


def main():
    import multiprocessing as mp
    import chi_sr
    global MU
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    half = len(sys.argv) > 2 and sys.argv[2] == "half"
    MU, points, fname = SETS["half" if half else "main"]                       # fork の前に決める(子が同じ MU を使う)
    t0 = time.time()
    path = os.path.join(HERE, "out", fname)
    res = json.load(open(path))["points"] if os.path.exists(path) else []
    have = {(r["gen"], r["M"], r["chi0"], r["log10_f"]) for r in res}
    todo = [p for p in points if p not in have]
    print("already solved %d, to solve %d" % (len(have), len(todo)), flush=True)
    with mp.get_context("fork").Pool(nproc) as pool:          # macOS の既定(spawn)ではなく fork
        for r in pool.imap_unordered(solve, todo, chunksize=1):
            res.append(r)
            print("%s M %.1f lf %.1f levels %d: valid %d/%d (%s) %.0f s" % (r["gen"], r["M"], r["log10_f"], r["levels"], r["n_valid"],
                                                                         len(r["ages_yr"]), r["reason"] or "full", r["secs"]), flush=True)
    model = chi_sr.ChiSR(os.path.join(HERE, "..", "..", "share", "chi_sr", "chi_sr_tables.npz"))
    for r in res:                                             # 単体版の値と印を同じ年齢で並べる
        t = np.array(r["ages_yr"])
        c, g = model(r["M"], r["chi0"], t, MU, 10.0 ** r["log10_f"])
        r["chi_table"] = [round(float(x), 4) for x in c]
        r["flag_table"] = [int(x) for x in g]
        nv = r["n_valid"]
        d = np.abs(np.array(r["chi"]) - c[:nv]) if nv else np.array([])
        r["max_abs_diff_valid"] = round(float(d.max()), 4) if nv else None
        r["age_at_max_diff_yr"] = float(t[int(np.argmax(d))]) if nv else None
        r["valid_to_yr"] = float(t[nv - 1]) if nv else 0.0
        a = np.array([r["alpha"]])
        c1 = float(model.chic(a, 1)[0])
        if r["gen"] == "FS":
            thr = FS_KEEP
        elif r["gen"] == "2G":
            thr = 0.69
        elif half:                                           # 観測の曲線(0.75e-12 eV の自由場、最後の年齢)+ 0.15
            thr = float(model(r["M"], r["chi0"], float(t[-1]), 0.75e-12, 10.0 ** 20.5)[0]) + 0.15
            thr = thr if thr <= r["chi0"] - 0.05 else None
        else:
            thr = c1 + 0.05 if c1 + 0.05 <= r["chi0"] - 0.05 else None
        tk = _cross(t, r["chi"], thr) if thr is not None and nv else None
        tt = _cross(t, c, thr) if thr is not None else None
        r["threshold"] = None if thr is None else round(thr, 4)
        r["t_cross_kinetic_yr"], r["t_cross_table_yr"] = tk, tt
        r["time_ratio_kinetic_over_table"] = round(tk / tt, 3) if tk and tt else None
    res.sort(key=lambda r: (r["gen"], r["M"], r["chi0"], r["log10_f"]))
    # 年齢の比の条件: 1 世代目が目標に届く時刻 / GW241011 の主星が 0.69 を下回る時刻(同じ f)。運動論と表のそれぞれで
    ratio = {}
    for r2 in (r for r in res if r["gen"] == "2G"):
        for r1 in (r for r in res if r["gen"] == "1G" and r["log10_f"] == r2["log10_f"]):
            for kind in ("kinetic", "table"):
                t1, t2 = r1[f"t_cross_{kind}_yr"], r2[f"t_cross_{kind}_yr"]
                if t1 and t2:
                    ratio.setdefault(f"chi0_2G_{r2['chi0']}_lf{r2['log10_f']}", {}).setdefault(kind, {})[f"{r1['M']:g}"] = round(t1 / t2, 2)
    with open(path, "w") as fo:
        json.dump(dict(mu_eV=MU, cap=CAP, target_1G="observed + 0.15" if half else "211 critical + 0.05", age_ratio_T1_over_T2=ratio,
                       points=res, secs=round(time.time() - t0, 1)), fo, indent=1)
    print("done in %.0f s" % (time.time() - t0))
    for r in res:
        nv = r["n_valid"]
        last = (r["chi"][-1], r["chi_table"][nv - 1]) if nv else (None, None)
        print("%s M %5.1f chi0 %.2f a %.3f lf %.1f L%d valid to %.2e yr (%s): kinetic %s table %s (flag %s); max |diff| %s; "
              "time to reach %s: kinetic/table = %s" % (
                  r["gen"], r["M"], r["chi0"], r["alpha"], r["log10_f"], r["levels"], r["valid_to_yr"], r["reason"] or "full", last[0], last[1],
                  r["flag_table"][nv - 1] if nv else "-", r["max_abs_diff_valid"], r["threshold"], r["time_ratio_kinetic_over_table"]))


if __name__ == "__main__":
    main()
