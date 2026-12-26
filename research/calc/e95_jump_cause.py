"""E95: E94 の跳びの原因(2026-12-25)。解き手の許容誤差を変えた実行、跳びの両側の準位の占有の時間変化、f への感度、544 の行のチャンネル別の内訳。

  zsh e95_jump_tol.sh            両側の 2 点を、許容誤差 1・0.1・0.01 倍で解く(out/work/e95_jump_tol/)
  ~/miniforge3/bin/python3 e95_jump_cause.py     読んで out/e95_jump_cause.json を書く
チャンネル別の内訳は、診断の出力(NL_RHS_TRACE=3.45e4,3.452e4 NL_LEVEL_TRACE=5,4,4 で解いた out/work/e95_jump_tol/tr/hi_grow/run.log)から読む。
"""
import json
import os
import re

import numpy as np

import e39_level_growth as G
import e94_jump_probe as E94
import reftab8 as R8

D = "out/work/e95_jump_tol"
LO, HI = 15.65725, 15.6575


def load(d):
    R = G.read_run(d)
    ok = R["t"] > 0
    lab = [G.label(k) for k in R["modes"]]
    return R["t"][ok], R["chi"][ok], {n: np.log10(np.maximum(R["u"][i][ok], 1e-300)) for i, n in enumerate(lab)}


def main():
    c1, c2 = (float(x[0]) for x in R8.crit(np.array([E94.ALPHA]))[:2])
    mid = 0.5 * (c1 + c2)
    out = dict(seed_log10=None, tolerance=[], sides={}, sensitivity={}, trace={})
    # (1) 許容誤差
    for side in ("lo", "hi"):
        for tol in ("1", "0.1", "0.01"):
            t, chi, u = load(os.path.join(D, "%s_t%s" % (side, tol)))
            b = np.flatnonzero(chi < mid)
            w = (t > 1e4) & (t < 1e5)
            out["tolerance"].append(dict(side=side, tol_scale=float(tol), t_drop2=float(t[b[0]]), peak_544=float(u["544"][w].max()), peak_433=float(u["433"][w].max()), n_saved=int(len(t))))
    # (2) 両側の時間変化(E94 の実行)
    rows = json.load(open("out/e94_jump_probe.json"))["rows"]
    rd = {r["log10f"]: r["round"] for r in rows}
    runs = {lf: load("out/work/e94_jump/r%d/lf%.5f" % (rd[lf], lf)) for lf in rd if 15.6555 <= lf <= 15.66}
    out["seed_log10"] = float(runs[LO][2]["544"][0])                      # 始めの占有(量子 1 個)
    ts = [1.5e4, 2.5e4, 3.0e4, 3.5e4, 3.75e4, 3.9e4, 4.5e4, 6e4, 1e5]
    for name, lf in (("lo", LO), ("hi", HI)):
        t, chi, u = runs[lf]
        out["sides"][name] = dict(log10f=lf, t_yr=ts, chi=[float(np.interp(np.log(x), np.log(t), chi)) for x in ts],
                                  **{n: [float(np.interp(np.log(x), np.log(t), u[n])) for x in ts] for n in ("211", "322", "433", "544", "644")},
                                  peak_544=float(u["544"][(t > 1e4) & (t < 1e5)].max()), t_211_gone=float(t[np.flatnonzero((t > 1e3) & (u["211"] < -50))[0]]) if np.any((t > 1e3) & (u["211"] < -50)) else None)
    # (3) f への感度: 決まった時刻の占有を log10 f に当てはめた傾き(跳びの f が小さい側の 8 点)
    lfs = np.array(sorted(l for l in runs if l <= LO))
    for n, tq in (("433", 30.0), ("433", 300.0), ("433", 2e4), ("322", 2e4), ("211", 2e4), ("544", 2e4), ("544", 3e4)):
        v = np.array([np.interp(np.log(tq), np.log(runs[l][0]), runs[l][2][n]) for l in lfs])
        out["sensitivity"]["%s_at_%g_yr" % (n, tq)] = dict(dlog10X_dlog10f=float(np.polyfit(lfs, v, 1)[0]), values=[float(x) for x in v])
    out["sensitivity"]["log10f"] = [float(x) for x in lfs]
    # (4) 544 の行の内訳(f が大きい側、t = 3.45e4 yr)
    log = open(os.path.join(D, "tr", "hi_grow", "run.log"), errors="replace").read()
    m = re.search(r"level trace 5-4-4: t = ([0-9.e+-]+).*?ln X = ([0-9.e+-]+)\s+per yr: SR ([0-9.e+-]+)\s+scattering ([0-9.e+-]+)\s+GW ([0-9.e+-]+)\s+total ([0-9.e+-]+)\s+channels (\d+)\s+skipped \(two at the floor\) (\d+)", log)
    ch = re.findall(r"lt (\S+)\s+([0-9.e+-]+) /yr", log[m.end():m.end() + 6000])
    seen = []
    for name, val in ch:
        if name in [x[0] for x in seen]:
            break
        seen.append((name, float(val)))
    out["trace"] = dict(t_yr=float(m.group(1)), ln_X=float(m.group(2)), SR=float(m.group(3)), scattering=float(m.group(4)), GW=float(m.group(5)), total=float(m.group(6)),
                        n_channels=int(m.group(7)), n_skipped_floor=int(m.group(8)), channels=seen[:6])
    json.dump(out, open("out/e95_jump_cause.json", "w"), indent=1)
    for r in out["tolerance"]:
        print(r)
    for k, v in out["sides"].items():
        print(k, {a: (np.round(b, 2).tolist() if isinstance(b, list) else b) for a, b in v.items()})
    print({k: round(v["dlog10X_dlog10f"], 1) for k, v in out["sensitivity"].items() if isinstance(v, dict)})
    print(out["trace"], out["seed_log10"])


if __name__ == "__main__":
    main()
