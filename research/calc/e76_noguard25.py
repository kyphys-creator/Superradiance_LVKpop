"""E76: 率の係数の 1e20 の切り捨てを外して、見本の 25 節(E61 と同じ節)を流し、切り捨てありの結果と比べる(2026-12-07、ユーザー「ほかの節でも流す」)。

読むもの(git に入れない):
  out/work/wm_noguard25 : NL_RATE_GUARD=1e300(切り捨てなし)、NL_AVG=1 NL_QSS=1 NL_T_REBASE=1、上限 600 秒、Mac で 4 並列。
  out/work/wm_qss25     : 切り捨てあり(E61 の実行。NL_AVG=1 NL_QSS=1、上限 1800 秒、8 並列。時計の置き直しなし)。
スピンの曲線は、表の準位の時刻 LT から e56 の chi_curve で作る(包絡だけ)。差は、両方が解けている時刻の中での最大。
出力は out/e76.json。実行: research/calc から `python3 e76_noguard25.py`。公開コードの値は写さない。
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out")
import e56_table_pass1 as E56  # noqa: E402

R = E56.R
W = os.path.join(HERE, "out", "work")


def load(d):
    z = np.load(os.path.join(W, d, "build8_00001.npz"), allow_pickle=True)
    keys = [tuple(int(v) for v in k) for k in z["key"]]
    return {k: dict(LT=z["LT"][i], status=int(z["status"][i]), tau=float(z["tau_valid"][i]), secs=float(z["secs"][i]),
                    reason=str(z["reason"][i]), chi0=float(z["chi0"][i])) for i, k in enumerate(keys)}


def main():
    A, B = load("wm_noguard25"), load("wm_qss25")
    assert set(A) == set(B) and len(A) == 25
    tg = np.asarray(R.G_LT)
    rows = []
    for k in A:
        a, b = A[k], B[k]
        al, sig, f, M, cs, chi0 = R.node_params(*k)
        ca, cb = E56.chi_curve(k, a["LT"]), E56.chi_curve(k, b["LT"])
        ok = 10.0 ** tg <= min(a["tau"], b["tau"]) * 1.00001
        oka = 10.0 ** tg <= a["tau"] * 1.00001
        rows.append(dict(key=list(k), alpha=float(al), log10f=float(np.log10(f)), M=float(M), chi0=float(chi0),
                         status_noguard=a["status"], status_guard=b["status"], reason_noguard=a["reason"], reason_guard=b["reason"],
                         secs_noguard=a["secs"], secs_guard=b["secs"], tau_noguard=a["tau"], tau_guard=b["tau"],
                         common_points=int(ok.sum()),
                         drop_noguard_common=float(chi0 - ca[ok][-1]) if ok.any() else None,
                         drop_guard_common=float(chi0 - cb[ok][-1]) if ok.any() else None,
                         drop_noguard_own=float(chi0 - ca[oka][-1]) if oka.any() else None,
                         dchi_max_common=float(np.abs(ca - cb)[ok].max()) if ok.any() else None))
    rows.sort(key=lambda r: (r["log10f"], r["alpha"]))

    def band(lo, hi):
        rr = [r for r in rows if lo <= r["log10f"] <= hi]
        d = [r["dchi_max_common"] for r in rr]
        return dict(log10f=[lo, hi], nodes=len(rr), dchi_max=max(d), dchi_min=min(d), n_diff_gt_1e3=sum(x > 1e-3 for x in d),
                    full_noguard=sum(r["status_noguard"] == 0 for r in rr), full_guard=sum(r["status_guard"] == 0 for r in rr),
                    secs_noguard_median=float(np.median([r["secs_noguard"] for r in rr])),
                    secs_guard_median=float(np.median([r["secs_guard"] for r in rr])),
                    drop_noguard_max=max(r["drop_noguard_common"] for r in rr), drop_guard_max=max(r["drop_guard_common"] for r in rr))

    res = dict(rows=rows, bands=[band(8.0, 9.0), band(9.5, 10.5), band(10.75, 10.75), band(11.25, 20.5)],
               full_noguard=sum(r["status_noguard"] == 0 for r in rows), full_guard=sum(r["status_guard"] == 0 for r in rows),
               wall_noguard=[r["key"] for r in rows if r["status_noguard"] != 0],
               reasons_noguard=sorted({r["reason_noguard"] for r in rows}), reasons_guard=sorted({r["reason_guard"] for r in rows}),
               tau_max=float(max(r["tau_noguard"] for r in rows)))
    json.dump(res, open(os.path.join(OUT, "e76.json"), "w"), indent=1, ensure_ascii=False)
    for r in rows:
        print("%-22s a=%.3f lf=%5.2f M=%3.0f chi0=%.4f | %d %d %-4s %-4s %6.0f %6.0f | %.3g %.3g | %.4f %.4f %.4f" % (
            tuple(r["key"]), r["alpha"], r["log10f"], r["M"], r["chi0"], r["status_noguard"], r["status_guard"], r["reason_noguard"],
            r["reason_guard"], r["secs_noguard"], r["secs_guard"], r["tau_noguard"], r["tau_guard"], r["drop_noguard_common"],
            r["drop_guard_common"], r["dchi_max_common"]))
    for b in res["bands"]:
        print(b)
    print(res["full_noguard"], res["full_guard"], res["reasons_noguard"], res["reasons_guard"])


if __name__ == "__main__":
    main()
