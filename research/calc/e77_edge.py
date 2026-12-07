"""E77: 1e20 の切り捨てでスピンの曲線が変わる f の境を、境の近くの 60 節で決める(2026-12-07、ユーザー「帯の境を決める」)。

節: log10 f = 8.75〜11.5 の 12 点 × (alpha の節 30・36・41・44、M = 1 Msun) と (alpha の節 44、M = 300 Msun)。スピンの節は p=1・js=20。
読むもの(git に入れない):
  out/work/wm_edge_noguard : NL_RATE_GUARD=1e300(切り捨てなし)
  out/work/wm_edge_guard   : 既定(1e20、切り捨てあり)
どちらも NL_AVG=1 NL_QSS=1 NL_T_REBASE=1、上限 600 秒、Mac で 6 並列(切り捨てのほかは同じ設定)。
比べ方は E76 と同じ(e76_noguard25.py)。出力は out/e77.json。実行: research/calc から `python3 e77_edge.py`。
"""
import json
import os

import numpy as np

import e76_noguard25 as E76

E56, R, OUT = E76.E56, E76.R, E76.OUT


def main():
    A, B = E76.load("wm_edge_noguard"), E76.load("wm_edge_guard")
    assert set(A) == set(B) and len(A) == 60
    tg = np.asarray(R.G_LT)
    rows = []
    for k in sorted(A, key=lambda k: (k[4], k[1], k[3])):
        a, b = A[k], B[k]
        al, sig, f, M, cs, chi0 = R.node_params(*k)
        ca, cb = E56.chi_curve(k, a["LT"]), E56.chi_curve(k, b["LT"])
        ok = 10.0 ** tg <= min(a["tau"], b["tau"]) * 1.00001
        oka = 10.0 ** tg <= a["tau"] * 1.00001
        rows.append(dict(key=list(k), alpha=float(al), log10f=float(np.log10(f)), M=float(M), chi0=float(chi0),
                         status_noguard=a["status"], status_guard=b["status"], secs_noguard=a["secs"], secs_guard=b["secs"],
                         tau_noguard=a["tau"], tau_guard=b["tau"], common_points=int(ok.sum()),
                         drop_noguard_common=float(chi0 - ca[ok][-1]) if ok.any() else None,
                         drop_guard_common=float(chi0 - cb[ok][-1]) if ok.any() else None,
                         drop_noguard_own=float(chi0 - ca[oka][-1]) if oka.any() else None,
                         dchi_max_common=float(np.abs(ca - cb)[ok].max()) if ok.any() else None))
    series = {}
    for r in rows:
        series.setdefault("a%.3f_M%g" % (r["alpha"], r["M"]), []).append(r)
    summ = {}
    for s, rr in series.items():
        d = [(r["log10f"], r["dchi_max_common"]) for r in rr]
        dif = [lf for lf, x in d if x is not None and x > 1e-3]
        summ[s] = dict(chi0=rr[0]["chi0"], diff_log10f=dif, lo=min(dif) if dif else None, hi=max(dif) if dif else None,
                       dchi_max=max(x for _, x in d if x is not None),
                       full_noguard=sum(r["status_noguard"] == 0 for r in rr), full_guard=sum(r["status_guard"] == 0 for r in rr))
    byf = {}
    for r in rows:
        byf.setdefault("%.2f" % r["log10f"], []).append(r["dchi_max_common"])
    res = dict(rows=rows, series=summ, by_log10f={k: dict(n_diff=sum(x > 1e-3 for x in v), dchi_max=max(v)) for k, v in byf.items()},
               full_noguard=sum(r["status_noguard"] == 0 for r in rows), full_guard=sum(r["status_guard"] == 0 for r in rows),
               secs_noguard_total=sum(r["secs_noguard"] for r in rows), secs_guard_total=sum(r["secs_guard"] for r in rows))
    json.dump(res, open(os.path.join(OUT, "e77.json"), "w"), indent=1, ensure_ascii=False)
    for s, rr in series.items():
        print(s, "chi0=%.4f" % rr[0]["chi0"])
        for r in rr:
            print("  lf=%5.2f st %d %d secs %4.0f %4.0f tau %.3g %.3g drop %.4f %.4f diff %.4f" % (
                r["log10f"], r["status_noguard"], r["status_guard"], r["secs_noguard"], r["secs_guard"], r["tau_noguard"],
                r["tau_guard"], r["drop_noguard_common"], r["drop_guard_common"], r["dchi_max_common"]))
    print(summ)
    print(res["by_log10f"], res["full_noguard"], res["full_guard"])


if __name__ == "__main__":
    main()
