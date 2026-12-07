"""E68: alpha=0.418 の節が 1.09e12 年で「不安定」で止まる所で、何が起きているか(2026-12-07、ユーザー「不安定の原因を調べる」)。

新しい実行はしない。E65(out/work/wm_qss_nocap)・E66(wm_qss_spot4)・E67(wm_qss_track)の記録と出力(git に入れない)を読む。
  - 止まったときの解法の知らせ(時刻、浮動小数点の刻み、歩の誤差の見積もり)
  - 止まる直前の準位の動き(数の対数): いちばん動いた準位、9-5-5 の育つ率、7-2-2 の減る率、床の値
出力は out/e68.json。実行: research/calc から `python3 e68_unstable.py`。公開コードの値は写さない。
"""
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out")
from e58_avg_trial import read_wm  # noqa: E402

NODE = "p0_a44_s13_f8_m1"
RUNS = dict(E65="wm_qss_nocap", E66="wm_qss_spot4", E67="wm_qss_track")
WATCH = [(9, 5, 5), (7, 2, 2), (6, 2, 2), (7, 3, 3), (4, 2, 2), (5, 3, 3), (5, 4, 4), (9, 8, 8)]


def main():
    res = {}
    for nm, w in RUNS.items():
        d = os.path.join("out", "work", w, NODE)
        txt = open(os.path.join(HERE, d, "run.log"), errors="replace").read()
        m = re.search(r"At t= (\S+), dt was forced below floating point epsilon (\S+), and step error estimate = (\S+)\.", txt)
        t, S, chi, M, modes = read_wm(os.path.join(HERE, d))
        L = np.log(np.maximum(S, 1e-300))
        mm = [tuple(x[:3]) for x in modes]
        r = dict(dir=d, warn_t_yr=float(m.group(1)), warn_eps_yr=float(m.group(2)), warn_err=float(m.group(3)), t_end_yr=float(t[-1]), eps_of_t_yr=float(np.spacing(t[-1])),
                 spin_end=float(chi[-1]), mass_end=float(M[-1]), floor_lnN=float(L[:, 0].min()), n_rows=len(t))
        k = 14
        r["dt_to_end_yr"] = [float(x) for x in (t[-1] - t[-k:])]
        r["lnN"] = {"-".join(map(str, q)): [float(x) for x in L[mm.index(q), -k:]] for q in WATCH}
        g = np.diff(L[:, -k:], axis=1) / np.maximum(np.diff(t[-k:]), 1e-300)
        r["rate_per_yr"] = {"-".join(map(str, q)): [float(x) for x in g[mm.index(q)]] for q in WATCH[:2]}
        dl = L[:, -1] - L[:, -k]
        r["most_moved"] = [dict(level="-".join(map(str, mm[i])), dlnN=float(dl[i]), lnN_end=float(L[i, -1])) for i in np.argsort(-np.abs(dl))[:6]]
        res[nm] = r
        print("\n== %s  %s" % (nm, d))
        print("stop: t %.10e  eps %.3e yr  err %.2f | eps(t) %.3e | spin %.7f | floor %.3f" % (r["warn_t_yr"], r["warn_eps_yr"], r["warn_err"], r["eps_of_t_yr"], r["spin_end"], r["floor_lnN"]))
        print("dt to end:", " ".join("%.3g" % x for x in r["dt_to_end_yr"]))
        for q in WATCH:
            print("%-7s" % "-".join(map(str, q)), " ".join("%8.2f" % x for x in r["lnN"]["-".join(map(str, q))]))
        for q in ("9-5-5", "7-2-2"):
            print("rate %s /yr:" % q, " ".join("%.3g" % x for x in r["rate_per_yr"][q]))
        print("most moved:", r["most_moved"])
    json.dump(res, open(os.path.join(OUT, "e68.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
