"""E107: 枝が分かれる前に、どの準位が占有数の下限まで落ちているか(2026-12-28)。

  ~/miniforge3/bin/python3 e107_levels.py      out/e107_levels.json

新しく解かない。E103・E105 の実行の記録(準位ごとの占有数の時間変化)を読む。比べる組は 2 つ。
  floor: 同じ点(log10 f = 14.77929688)で、下限だけが違う 2 つの実行(下限 1 は速い枝、下限 0.5 は遅い枝。最初の状態は同じ)
  f:     同じ下限 1 で、隣の点どうし(14.77929688 は速い枝、14.78125 は遅い枝)
占有数は量子 1 個を 1 とする。「上がる」「下がる」は、占有数が 10^30 を上へ、下へ横切ること。時刻は対数で等間隔の 4000 点に内挿して比べる。
"""
import glob
import json
import os
from collections import Counter

import numpy as np

import e100_boundary as E
import e103_seed as E103
import e105_seed_floor as E105
import wmtab

L10 = np.log(10.0)
THR = 30.0
YR = 3.156e7 * 1.519e15                     # 1 yr を 1/eV で(wmtab と同じ換算の桁。log10(mu T) の表示だけに使う)
MU = E.ALPHA / (wmtab.GNEW * E.M)


def load(d):
    f = glob.glob(os.path.join(d, "States_*.dat"))[0]
    bn = os.path.basename(f)[7:]
    S, t, a = np.loadtxt(f), np.loadtxt(os.path.join(d, "Time_" + bn)), np.loadtxt(os.path.join(d, "Spin_" + bn))
    m = [tuple(int(v) for v in r[:3]) for r in np.loadtxt(os.path.join(d, "Modes_" + bn))]
    ok = t > 0
    return t[ok], S[:, ok], a[ok], m


def on_grid(R, tg, q):
    t, S, a, m = R
    occ = np.array([np.interp(np.log(tg), np.log(t), np.log(np.maximum(s, 1e-300))) for s in S]) / L10 - np.log10(q)
    return occ, np.interp(np.log(tg), np.log(t), a)


def events(occ, tg, m):
    ev = []
    for i, o in enumerate(occ):
        ch = np.diff((o > THR).astype(int))
        ev += [(float(tg[k + 1]), "+" if ch[k] > 0 else "-", m[i]) for k in np.where(ch != 0)[0]]
    return sorted(ev)


def dips(o, tg):
    """下がってから次に上がるまでの、占有数の最小(log10)。"""
    ch = np.diff((o > THR).astype(int))
    f, r = np.where(ch < 0)[0], np.where(ch > 0)[0]
    return [float(o[k + 1: r[r > k][0] + 1].min()) for k in f if (r > k).any()]


def compare(dA, dB, q):
    A, B = load(dA), load(dB)
    tg = np.geomspace(0.13, min(A[0][-1], B[0][-1]), 4000)
    oA, sA = on_grid(A, tg, q)
    oB, sB = on_grid(B, tg, q)
    m = A[3]
    eA, eB = events(oA, tg, m), events(oB, tg, m)
    n = 0
    while n < min(len(eA), len(eB)) and eA[n][1:] == eB[n][1:]:
        n += 1
    kd = int(np.argmax(np.abs(sA - sB) > 0.003))
    held = lambda o: [list(m[i]) for i in range(len(m)) if o[i, kd] > THR]
    out = dict(n_same_events=n, first_different=dict(A=[eA[n][0], eA[n][1], list(eA[n][2])], B=[eB[n][0], eB[n][1], list(eB[n][2])]),
               t_first_different_yr=eA[n][0], log10_muT_first_different=float(np.log10(eA[n][0] * MU * YR)), spin_first_different=float(np.interp(eA[n][0], tg, sA)),
               max_abs_dlnT_common=float(max(abs(np.log(b[0] / a[0])) for a, b in zip(eA[:n], eB[:n]))), grid_step_lnT=float(np.log(tg[1] / tg[0])),
               t_spin_differs_yr=float(tg[kd]), log10_muT_spin_differs=float(np.log10(tg[kd] * MU * YR)), levels_held_then=dict(A=held(oA), B=held(oB)),
               rises=dict(A={str(k): v for k, v in Counter(e[2] for e in eA if e[1] == "+").items()}, B={str(k): v for k, v in Counter(e[2] for e in eB if e[1] == "+").items()}),
               n_levels=len(m), n_levels_rising=dict(A=len({e[2] for e in eA if e[1] == "+"}), B=len({e[2] for e in eB if e[1] == "+"})), dips={})
    for lev in ((3, 2, 2), (5, 2, 2)):
        i = m.index(lev)
        dA_, dB_ = dips(oA[i], tg), dips(oB[i], tg)
        out["dips"][str(lev)] = dict(A=dict(n=len(dA_), n_within_0p1_of_floor=None, mins=dA_), B=dict(n=len(dB_), mins=dB_))
    return out


def main():
    x = 14.77929688
    q = float(np.loadtxt(glob.glob(os.path.join(E103.rdir("1", x), "States_*.dat"))[0])[0, 0])   # 時刻 0 の占有数 = 量子 1 個
    out = dict(log10f=x, quantum=q,
               floor=compare(E103.rdir("1", x), E105.rdir("1", "0.5", x), q),
               f=compare(E103.rdir("1", x), E103.rdir("1", 14.78125), q))
    for k, fl in (("A", 0.0), ("B", np.log10(0.5))):
        for lev, d in out["floor"]["dips"].items():
            d[k]["n_within_0p1_of_floor"] = int(sum(abs(v - fl) < 0.1 for v in d[k]["mins"]))
    for name in ("floor", "f"):
        c = out[name]
        print(name, "same events:", c["n_same_events"], "first different:", c["first_different"], "log10 muT %.3f spin %.3f" % (c["log10_muT_first_different"], c["spin_first_different"]),
              "max |dlnT| before: %.3f (grid %.4f)" % (c["max_abs_dlnT_common"], c["grid_step_lnT"]))
        print("   spin differs at %.3g yr (log10 muT %.2f); levels held: A %s B %s" % (c["t_spin_differs_yr"], c["log10_muT_spin_differs"], c["levels_held_then"]["A"], c["levels_held_then"]["B"]))
        print("   rises A", c["rises"]["A"], "\n   rises B", c["rises"]["B"])
        for lev, d in c["dips"].items():
            print("   dips", lev, {k: (v["n"], v.get("n_within_0p1_of_floor"), [round(z, 1) for z in v["mins"]]) for k, v in d.items()})
    json.dump(out, open(os.path.join(E.HERE, "out", "e107_levels.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
