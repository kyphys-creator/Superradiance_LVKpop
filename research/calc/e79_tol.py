"""E79: 切り捨てなしの実行の、許す誤差への強さ(2026-12-07、ユーザー「許す誤差を確かめる」)。

E77・E78 の 75 節(切り捨てなし、NL_RATE_GUARD=1e300)を、解法の相対の誤差をまとめて掛ける切り替え NL_RELTOL_SCALE で流し直す。
読むもの(git に入れない):
  out/work/wm_edge_noguard・wm_edge2_noguard : 既定(掛ける数 1。準位 1e-7、スピンと質量 1e-10)
  out/work/wm_tol_tight : 0.01 倍      out/work/wm_tol_loose : 100 倍
ほかの設定は同じ(NL_AVG=1 NL_QSS=1 NL_T_REBASE=1、上限 600 秒、Mac で 6 並列)。比べ方は E76 と同じ。
出力は out/e79.json。実行: research/calc から `python3 e79_tol.py`。
"""
import json
import os

import numpy as np

import e76_noguard25 as E76

E56, R, OUT = E76.E56, E76.R, E76.OUT


def cmp(X, D):
    tg = np.asarray(R.G_LT)
    rows = []
    for k in sorted(X, key=lambda k: (k[4], k[1], k[3])):
        a, b = X[k], D[k]
        al, sig, f, M, cs, chi0 = R.node_params(*k)
        ca, cb = E56.chi_curve(k, a["LT"]), E56.chi_curve(k, b["LT"])
        ok = 10.0 ** tg <= min(a["tau"], b["tau"]) * 1.00001
        m = np.isfinite(a["LT"]) & np.isfinite(b["LT"])
        with np.errstate(invalid="ignore"):
            dlt = float(np.abs(a["LT"] - b["LT"])[m].max()) if m.any() else 0.0
        rows.append(dict(key=list(k), alpha=float(al), log10f=float(np.log10(f)), M=float(M), status=a["status"], status_default=b["status"],
                         secs=a["secs"], secs_default=b["secs"], tau=a["tau"],
                         dchi_max_common=float(np.abs(ca - cb)[ok].max()) if ok.any() else None, dLT_max=dlt,
                         levels_mismatch=int((np.isfinite(a["LT"]) != np.isfinite(b["LT"]))[: len(a["LT"])].sum()) if a["status"] == 0 else None))
    d = np.array([r["dchi_max_common"] for r in rows])
    top = sorted(rows, key=lambda r: -r["dchi_max_common"])[:5]
    return dict(rows=rows, full=sum(r["status"] == 0 for r in rows), not_full=[r["key"] for r in rows if r["status"] != 0],
                dchi_max=float(d.max()), n_zero=int((d == 0).sum()), n_gt_1e3=int((d > 1e-3).sum()), n_gt_1e2=int((d > 1e-2).sum()),
                dLT_max=max(r["dLT_max"] for r in rows), secs_total=sum(r["secs"] for r in rows),
                secs_default_total=sum(r["secs_default"] for r in rows),
                top=[dict(alpha=r["alpha"], log10f=r["log10f"], M=r["M"], dchi=r["dchi_max_common"], status=r["status"], tau=r["tau"]) for r in top])


def main():
    D = {**E76.load("wm_edge_noguard"), **E76.load("wm_edge2_noguard")}
    res = dict(tight=cmp(E76.load("wm_tol_tight"), D), loose=cmp(E76.load("wm_tol_loose"), D))
    json.dump(res, open(os.path.join(OUT, "e79.json"), "w"), indent=1, ensure_ascii=False)
    for n in ("tight", "loose"):
        print(n, {k: v for k, v in res[n].items() if k != "rows"})


if __name__ == "__main__":
    main()
