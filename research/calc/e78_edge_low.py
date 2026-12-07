"""E78: 1e20 の切り捨てが答えを変える範囲の下の境を、log10 f = 8.0〜8.5 の 15 節で調べる(2026-12-07、ユーザー「下の境をさらに探す」)。

節: log10 f = 8.0・8.25・8.5 × E77 と同じ 5 系列(alpha の節 30・36・41・44 の M = 1 Msun、alpha の節 44 の M = 300 Msun。スピンの節は p=1・js=20)。
読むもの(git に入れない): out/work/wm_edge2_noguard(NL_RATE_GUARD=1e300)、out/work/wm_edge2_guard(既定 1e20)。設定は E77 と同じ
(NL_AVG=1 NL_QSS=1 NL_T_REBASE=1、上限 600 秒、Mac で 6 並列)。比べ方は E76・E77 と同じ。
出力は out/e78.json。実行: research/calc から `python3 e78_edge_low.py`。
"""
import json
import os

import numpy as np

import e76_noguard25 as E76

E56, R, OUT = E76.E56, E76.R, E76.OUT


def main():
    A, B = E76.load("wm_edge2_noguard"), E76.load("wm_edge2_guard")
    assert set(A) == set(B) and len(A) == 15
    tg = np.asarray(R.G_LT)
    rows = []
    for k in sorted(A, key=lambda k: (k[4], k[1], k[3])):
        a, b = A[k], B[k]
        al, sig, f, M, cs, chi0 = R.node_params(*k)
        ca, cb = E56.chi_curve(k, a["LT"]), E56.chi_curve(k, b["LT"])
        ok = 10.0 ** tg <= min(a["tau"], b["tau"]) * 1.00001
        oka, okb = 10.0 ** tg <= a["tau"] * 1.00001, 10.0 ** tg <= b["tau"] * 1.00001
        rows.append(dict(key=list(k), alpha=float(al), log10f=float(np.log10(f)), M=float(M), chi0=float(chi0),
                         status_noguard=a["status"], status_guard=b["status"], secs_noguard=a["secs"], secs_guard=b["secs"],
                         tau_noguard=a["tau"], tau_guard=b["tau"], common_points=int(ok.sum()),
                         drop_noguard_own=float(chi0 - ca[oka][-1]) if oka.any() else None,
                         drop_guard_own=float(chi0 - cb[okb][-1]) if okb.any() else None,
                         dchi_max_common=float(np.abs(ca - cb)[ok].max()) if ok.any() else None))
    res = dict(rows=rows, full_noguard=sum(r["status_noguard"] == 0 for r in rows), full_guard=sum(r["status_guard"] == 0 for r in rows),
               n_diff=sum((r["dchi_max_common"] or 0) > 1e-3 for r in rows),
               secs_noguard_total=sum(r["secs_noguard"] for r in rows), secs_guard_total=sum(r["secs_guard"] for r in rows))
    json.dump(res, open(os.path.join(OUT, "e78.json"), "w"), indent=1, ensure_ascii=False)
    for r in rows:
        print("a=%.3f M=%3.0f lf=%.2f st %d %d secs %4.0f %4.0f tau %.3g %.3g pts %d drop %.4f %s diff %s" % (
            r["alpha"], r["M"], r["log10f"], r["status_noguard"], r["status_guard"], r["secs_noguard"], r["secs_guard"], r["tau_noguard"],
            r["tau_guard"], r["common_points"], r["drop_noguard_own"], r["drop_guard_own"], r["dchi_max_common"]))
    print({k: v for k, v in res.items() if k != "rows"})


if __name__ == "__main__":
    main()
