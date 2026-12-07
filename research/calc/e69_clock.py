"""E69: 1.09e12 年の「不安定」は時刻の刻みのせいか、の確かめ(2026-12-07、ユーザー「見立てを確かめる」)。

E67 の実行(out/work/wm_qss_track)の、終わりから 3 行目の状態を、ふつうの解法(切り替えなし)で 2 通りに続けた実行を読む(out/work/wm_floor_test、git に入れない):
  ctrl  : 時刻をそのまま(1.09e12 年)
  shift : 同じ状態で、時刻だけ 100 年に書き換え(tau_max 1e6 年、上限 900 秒)
出すもの: 終わり方・歩の数・解法の知らせ、shift の準位の動き(続けてからの時間ごとの ln N)、いちばん動いた準位、歩幅。
出力は out/e69.json。実行: research/calc から `python3 e69_clock.py`。公開コードの値は写さない。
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
WATCH = [(9, 5, 5), (7, 2, 2), (7, 3, 3), (4, 2, 2), (9, 8, 8), (6, 2, 2), (5, 3, 3), (6, 5, 5), (11, 10, 8), (6, 5, 4), (9, 4, 4)]
AFTER = [0.0, 0.17, 0.66, 1.13, 3.0, 10.0, 50.0, 200.0, 900.0, 3000.0, 1.0e4, 2.0e4, 3.9e4]


def main():
    res = {}
    for nm in ("ctrl", "shift"):
        d = os.path.join("out", "work", "wm_floor_test", nm, NODE)
        txt = open(os.path.join(HERE, d, "run.log"), errors="replace").read()
        st = re.search(r"Resuming with overridden u0 at t_start=(\S+)\s+spin=(\S+)\s+mass=(\S+)", txt)
        rc = re.search(r"solver retcode: (\w+)\s+t_end = (\S+) of (\S+)\s+\[setup \S+ s, integration (\S+) s, (\d+) steps, (\d+) RHS calls", txt)
        w = re.search(r"At t= (\S+), dt was forced below floating point epsilon (\S+), and step error estimate = (\S+)\.", txt)
        t, S, chi, M, modes = read_wm(os.path.join(HERE, d))
        L = np.log(np.maximum(S, 1e-300))
        mm = [tuple(x[:3]) for x in modes]
        t0 = float(st.group(1))
        r = dict(dir=d, t_start_yr=t0, spin_start=float(st.group(2)), mass_start=float(st.group(3)), retcode=rc.group(1), t_end_yr=float(rc.group(2)), advanced_yr=float(rc.group(2)) - t0,
                 integration_s=float(rc.group(4)), steps=int(rc.group(5)), rhs_calls=int(rc.group(6)), wall=("wall-clock limit at" in txt), spin_end=float(chi[-1]), mass_end=float(M[-1]),
                 eps_of_t_start_yr=float(np.spacing(t0)), floor_lnN=float(L[:, 0].min()))
        if w:
            r.update(warn_t_yr=float(w.group(1)), warn_eps_yr=float(w.group(2)), warn_err=float(w.group(3)))
        if nm == "shift":
            idx = [min(int(np.searchsorted(t, t0 + x)), len(t) - 1) for x in AFTER] + [len(t) - 1]
            idx[0] = 1
            r["after_yr"] = [float(t[i] - t0) for i in idx]
            r["lnN"] = {"-".join(map(str, q)): [float(L[mm.index(q), i]) for i in idx] for q in WATCH}
            r["spin"] = [float(chi[i]) for i in idx]
            i7 = mm.index((7, 2, 2))
            hit = np.where(L[i7, 1:] <= r["floor_lnN"] + 1e-6)[0]
            r["t_722_floor_after_yr"] = float(t[1 + hit[0]] - t0) if len(hit) else None
            i9 = mm.index((9, 5, 5))
            r["lnN_955_max"] = float(L[i9, 1:].max())
            hit9 = np.where((L[i9, 1:] <= r["floor_lnN"] + 1e-6) & (t[1:] > t[1 + int(np.argmax(L[i9, 1:]))]))[0]
            r["t_955_floor_after_yr"] = float(t[1 + hit9[0]] - t0) if len(hit9) else None
            dl = L[:, -1] - L[:, 1]
            r["most_moved"] = [dict(level="-".join(map(str, mm[i])), dlnN=float(dl[i]), lnN_end=float(L[i, -1])) for i in np.argsort(-np.abs(dl))[:10]]
            late = t > t0 + 1.0e4
            r["late_rows"] = int(late.sum())
            r["late_median_dt_yr"] = float(np.median(np.diff(t[late])))
            r["mean_step_yr"] = r["advanced_yr"] / r["steps"]
            r["spin_change"] = float(chi[-1] - chi[1])
        res[nm] = r
        print("\n==", nm, json.dumps({k: v for k, v in r.items() if k not in ("lnN", "spin", "most_moved", "after_yr")}, ensure_ascii=False))
        if nm == "shift":
            print("after:", " ".join("%9.3g" % x for x in r["after_yr"]))
            for q in WATCH:
                print("%-8s" % "-".join(map(str, q)), " ".join("%9.2f" % x for x in r["lnN"]["-".join(map(str, q))]))
            for x in r["most_moved"]:
                print("moved", x)
    json.dump(res, open(os.path.join(OUT, "e69.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
