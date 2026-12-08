"""E81: alpha > 0.3728 の 4 つの節で、m = 1 の準位の扱いがスピンの曲線をどれだけ動かすか(2026-12-07、ユーザー「影響をもっと調べてから決める」)。

節: alpha の節 43〜46(0.382・0.418・0.457・0.5)× スピンの節 4・12・20(区分 1)× log10 f = 11.25・12・13・15、M = 1 Msun。48 節。
読むもの(git に入れない):
  out/work/wm_m1_cap : すべての準位(m = 1 の準位は占有の上限まで育つ。表と同じ扱い)
  out/work/wm_m1_off : m = 1 の準位を落とす(手元の写しの切り替え NL_KEEP_LEVELS=nom1)
どちらも切り捨ては既定(1e20)、NL_AVG=1 NL_QSS=1 NL_T_REBASE=1、上限 600 秒、Mac で 6 並列。比べ方は E76 と同じ。
out/work/wmprod・wmprod2 からは、表の節の数え上げ(D24 の範囲、時間切れの節)も出す。
出力は out/e81.json。実行: research/calc から `python3 e81_m1.py`。
"""
import json
import os

import numpy as np

import e76_noguard25 as E76

E56, R, OUT = E76.E56, E76.R, E76.OUT


def counts():
    """本番の 1 回目(out/work/wmprod)と、log10 f >= 16 の解き直し(out/work/wmprod2)の節を、D24 の範囲で数える。"""
    import collections
    import glob

    def ld(d):
        K, S, T = [], [], []
        for f in glob.glob(os.path.join(E76.W, d, "build8_0*.npz")):
            z = np.load(f, allow_pickle=True)
            K.append(z["key"]); S.append(z["status"]); T.append(z["tau_valid"])
        return np.vstack(K), np.concatenate(S), np.concatenate(T)

    K, S, T = ld("wmprod")
    K2, S2, _ = ld("wmprod2")
    ok2 = {tuple(int(v) for v in k) for k, s_ in zip(K2, S2) if s_ == 0}
    fixed = np.array([tuple(int(v) for v in k) in ok2 for k in K])
    lowf, hia = K[:, 3] <= 12, K[:, 1] >= 43
    keep = ~lowf
    wall = (S != 0)
    left = wall & keep & ~fixed
    lf = np.asarray(R.LF_NODES)[K[:, 3]]
    byf = collections.Counter(int(np.floor(x)) for x in lf[left])
    return dict(nodes=int(len(S)), wall=int(wall.sum()), lowf_nodes=int(lowf.sum()), lowf_wall=int((wall & lowf).sum()),
                high_alpha_nodes=int(hia.sum()), high_alpha_wall=int((wall & hia).sum()), kept_nodes=int(keep.sum()), kept_wall=int((wall & keep).sum()),
                retried_f16=int(len(S2)), solved_f16=int(len(ok2)), left=int(left.sum()), left_frac=float(left.sum() / keep.sum()),
                left_f_below_16=int((left & (K[:, 3] < 32)).sum()), left_f_16_up=int((left & (K[:, 3] >= 32)).sum()),
                left_by_piece={str(k): int(v) for k, v in collections.Counter(int(x) for x in K[left][:, 0]).items()},
                left_by_log10f_floor={str(k): int(v) for k, v in sorted(byf.items())}, left_high_alpha=int((left & hia).sum()),
                left_tau_median=float(np.median(T[left])), left_tau_ge_0p1=float((T[left] >= 0.1).mean()))


def main():
    A, B = E76.load("wm_m1_cap"), E76.load("wm_m1_off")
    assert set(A) == set(B) and len(A) == 48
    tg = np.asarray(R.G_LT)
    rows = []
    for k in sorted(A, key=lambda k: (k[1], k[2], k[3])):
        a, b = A[k], B[k]
        al, sig, f, M, cs, chi0 = R.node_params(*k)
        chi_edge = float(R.node_params(k[0], k[1], 0, k[3], k[4])[5])      # the lower end of piece 1 (the m = 1 threshold)
        ca, cb = E56.chi_curve(k, a["LT"]), E56.chi_curve(k, b["LT"])
        ok = 10.0 ** tg <= min(a["tau"], b["tau"]) * 1.00001
        d = np.abs(ca - cb)[ok]
        rows.append(dict(key=list(k), alpha=float(al), log10f=float(np.log10(f)), chi0=float(chi0), above_edge=float(chi0 - chi_edge),
                         status_cap=a["status"], status_off=b["status"], tau_cap=a["tau"], tau_off=b["tau"], secs_cap=a["secs"], secs_off=b["secs"],
                         drop_cap_end=float(chi0 - ca[ok][-1]), drop_off_end=float(chi0 - cb[ok][-1]),
                         dchi_max=float(d.max()), dchi_end=float(abs(ca[ok][-1] - cb[ok][-1]))))
    by = {}
    for r in rows:
        by.setdefault("%.3f" % r["alpha"], []).append(r)
    summ = {a: dict(dchi_max=max(r["dchi_max"] for r in rr), dchi_end_max=max(r["dchi_end"] for r in rr), above_edge_max=max(r["above_edge"] for r in rr),
                    full_cap=sum(r["status_cap"] == 0 for r in rr), full_off=sum(r["status_off"] == 0 for r in rr)) for a, rr in by.items()}
    cnt = counts()
    print(cnt)
    res = dict(rows=rows, by_alpha=summ, table_counts=cnt, full_cap=sum(r["status_cap"] == 0 for r in rows), full_off=sum(r["status_off"] == 0 for r in rows))
    json.dump(res, open(os.path.join(OUT, "e81.json"), "w"), indent=1, ensure_ascii=False)
    for r in rows:
        print("a=%.3f chi0=%.4f (+%.4f) lf=%5.2f st %d %d tau %.3g %.3g drop cap %.4f off %.4f  diff max %.4f end %.4f" % (
            r["alpha"], r["chi0"], r["above_edge"], r["log10f"], r["status_cap"], r["status_off"], r["tau_cap"], r["tau_off"],
            r["drop_cap_end"], r["drop_off_end"], r["dchi_max"], r["dchi_end"]))
    print(summ, res["full_cap"], res["full_off"])


if __name__ == "__main__":
    main()
