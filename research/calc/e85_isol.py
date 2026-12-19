"""E85: 両隣から外れた節・質量が増えた節を QSS なしで解いた結果(e85_noqss.sh)を、解き直し(tight、wmprod8)・もとの表・f の両隣と比べる。
物差しは履歴の |dchi| の最大。隣とは f^2 t をそろえて比べる。実行(research/calc から): ~/miniforge3/bin/python3 e85_isol.py [フォルダ]"""
import sys
import numpy as np
import e83_scaling as S
import e84_compare as C
import reftab8 as R
import wmtab

KEYS = [(1,41,4,15,0),(1,41,6,14,0),(1,42,15,13,0),(1,42,1,15,1),(1,42,8,15,1),(1,41,9,17,0),(1,42,9,18,0),(1,40,13,17,0),(1,40,4,16,0),(1,36,20,20,0),(1,36,14,20,0),(1,35,2,20,1),(1,42,15,18,0)]


def main(d="out/work/wm_noqss"):
    z0 = np.load(C.TAB); z = {k: z0[k] for k in ("LT_p1", "RZ_p1", "status_p1", "tau_valid_p1")}
    t = C.load("wmprod8")
    best = lambda k: t[k] if k in t and t[k]["status"] == 0 else (C.tabrec(z, k) if z["status_p1"][k[1:]] == 0 else None)
    for k in KEYS:
        r = wmtab.read_run(d + "/" + wmtab.node_tag(k))
        if r is None or not r["success"]:
            continue
        a, sig, f, M, cs, chi0 = R.node_params(*k)
        lq = np.log10(r["t"] * a / (wmtab.GNEW * M))
        mine = lambda q: np.interp(q, lq, r["chi"])
        out = ["%s" % (k,)]
        for nm, rec in (("tight", t.get(k)), ("table", C.tabrec(z, k))):
            if rec is not None and rec["status"] == 0:
                out.append("%s %.4f" % (nm, np.abs(C.hist(rec, k) - mine(S.LQ))[S.LQ > lq[0]].max()))
        for n in (-1, 1):
            kn = k[:3] + (k[3] + n, k[4]); rec = best(kn)
            if rec is None: continue
            sh = 0.5 * n                                  # 隣の節の時刻 = 自分の時刻 - sh(f^2 t をそろえる)
            m = (S.LQ - sh <= S.LQ[-1]) & (S.LQ > lq[0])
            c = S.chi_of(S.b_of(rec["LT"], rec["RZ"], S.LQ - sh), 1, sig, cs)
            out.append("f%+d %.4f" % (n, np.abs(c - mine(S.LQ))[m].max()))
        print("  ".join(out))


if __name__ == "__main__":
    main(*sys.argv[1:])
