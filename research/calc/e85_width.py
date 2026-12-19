"""E85: 未確定の節(e85_vote.npz の pick == '-')で、候補どうしがどれだけ違うかを測る(幅と値の入れ方を決める材料)。
候補: N(QSS なし)・T(QSS ありの解き直し)・O(もとの表)と、f の両隣を縮尺則でつないだ値。
幅 = 履歴の各時刻での (最大 - 最小) の、履歴全体での最大。実行(research/calc から): ~/miniforge3/bin/python3 e85_width.py [判定のファイル]"""
import collections
import numpy as np
import e83_scaling as S, e84_compare as C, reftab8 as R
import e85_vote as V

z0 = np.load(C.TAB); z = {k: z0[k] for k in ("LT_p1", "RZ_p1", "status_p1", "tau_valid_p1")}
mod = S.modified(); t8 = C.load("wmprod8"); t9 = C.load("wmprod9")
bad8 = {k for k in t8 if t8[k]["status"] == 0 and V.massgain("wmprod8", k)}; bad9 = {k for k in t9 if t9[k]["status"] == 0 and V.massgain("wmprod9", k)}
def cands(k):
    c = {}
    if k in t9 and t9[k]["status"] == 0 and k not in bad9: c["N"] = t9[k]
    if k in t8 and t8[k]["status"] == 0 and k not in bad8: c["T"] = t8[k]
    if z["status_p1"][k[1:]] == 0: c["O"] = C.tabrec(z, k)
    return c
def best(k):
    if not (13 <= k[3] <= 22): return None
    if k not in mod: return C.tabrec(z, k) if z["status_p1"][k[1:]] == 0 else None
    c = cands(k); return next((c[a] for a in "NTO" if a in c), None)
def nb_pred(k, kb, rb):
    """隣 kb の解から、節 k の履歴を縮尺則で作る(S.LQ の上。届かない所は NaN)。"""
    n = kb[3] - k[3]; _, sig, _, _, cs, _ = R.node_params(*k)
    lq = S.LQ + .5 * n                       # 隣の節での同じ f^2 t
    h = S.chi_of(S.b_of(rb["LT"], rb["RZ"], lq), 1, sig, cs)
    return np.where(lq <= S.LQ[-1] + 1e-9, h, np.nan)
import sys
v = np.load(sys.argv[1] if len(sys.argv) > 1 else "out/work/e85_vote.npz"); und = [tuple(int(x) for x in k) for k, p in zip(v["key"], v["pick"]) if p == "-"]
rows = []; sets = collections.Counter()
for k in und:
    c = cands(k); H = {a: C.hist(r, k) for a, r in c.items()}
    for kb in (k[:3] + (k[3] - 1, k[4]), k[:3] + (k[3] + 1, k[4])):
        rb = best(kb)
        if rb is not None: H["B%+d" % (kb[3] - k[3])] = nb_pred(k, kb, rb)
    A = np.array(list(H.values())); own = np.array([H[a] for a in c])
    w_all = float(np.nanmax(np.nanmax(A, 0) - np.nanmin(A, 0))); w_own = float((own.max(0) - own.min(0)).max()) if len(own) > 1 else 0.0
    fin = float(np.nanmax(A[:, -1]) - np.nanmin(A[:, -1])); sp = np.nanmax(A, 0) - np.nanmin(A, 0); dex = 0.02 * float((sp > 0.03).sum())
    sets["".join(sorted(c))] += 1; rows.append((k, w_own, w_all, fin, len(c), dex))
print("undetermined", len(rows), "own candidates available:", dict(sets))
for nm, i in (("own candidates (N,T,O)", 1), ("own + neighbours", 2), ("final-age spread, own + neighbours", 3)):
    x = np.array([r[i] for r in rows])
    print("%-36s quantiles .5 .75 .9 .95 .99 max: %s | <=0.005 %d  >0.03 %d  >0.05 %d  >0.10 %d" % (nm, np.round(np.quantile(x, [.5, .75, .9, .95, .99, 1]), 4), (x <= .005).sum(), (x > .03).sum(), (x > .05).sum(), (x > .10).sum()))
x = np.array([r[5] for r in rows]); print("span of log10(age) where spread > 0.03, in dex: quantiles .25 .5 .75 .9 max", np.round(np.quantile(x, [.25, .5, .75, .9, 1]), 2), "(history spans %.1f dex)" % (S.LQ[-1] - S.LQ[0]))
x = np.array([r[2] for r in rows]); print("histogram of own+neighbours width:", np.histogram(x, [0, .005, .01, .02, .03, .04, .05, .07, .1, .3])[0])
print("largest:", [(r[0], round(r[2], 3)) for r in sorted(rows, key=lambda r: -r[2])[:8]])
np.savez("out/work/e85_width.npz", key=np.array([r[0] for r in rows]), w_own=np.array([r[1] for r in rows]), w_all=np.array([r[2] for r in rows]))
