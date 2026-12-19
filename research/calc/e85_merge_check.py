"""E85: 新しい表(reftab8_wm_20261218)の検算。
 (1) 問題の範囲の外の節は、もとの表(20261212)とビット単位で同じ。区分 0・-1・-2 は全部同じ。
 (2) f の隣どうしの縮尺則(区分 1、f idx 13〜22、alpha idx 29〜42)で 0.005 を越える組の数を、もとの表と新しい表で比べる。未確定の節を含む組は別に数える。
 (3) 表を引いた値(lookup8)を無作為の点でもとの表と比べ、差の出る点が変えた節の近くだけか見る。
実行(research/calc から): ~/miniforge3/bin/python3 e85_merge_check.py"""
import numpy as np
import e83_scaling as S, e84_compare as C, reftab8 as R8, sr
import e85_vote as V

OLD, NEW = C.TAB, "out/work/reftab8_wm_20261218.npz"
zo, zn = dict(np.load(OLD)), dict(np.load(NEW))       # 全部を先に読む(NpzFile のまま添字で引くと毎回読み直す)
und = zn["und_p1"]; v = np.load("out/work/e85_vote.npz"); rng_nodes = np.zeros(und.shape, bool); rng_nodes[tuple(v["key"][:, 1:].T)] = True
same = lambda a, b: np.array_equal(a, b, equal_nan=(np.asarray(a).dtype.kind == "f"))
for k in zo:
    if k in ("provenance", "LT_p1", "RZ_p1", "KI_p1", "KS_p1"): continue
    assert same(zo[k], zn[k]), k
assert same(zo["LT_p1"][~rng_nodes], zn["LT_p1"][~rng_nodes]) and same(zo["RZ_p1"][~rng_nodes], zn["RZ_p1"][~rng_nodes])
print("(1) ok: outside the %d nodes of the problem range, bit-identical; KI differs in %d node-blocks, KS in %d" % (rng_nodes.sum(), (zo["KI_p1"] != zn["KI_p1"]).sum(), (zo["KS_p1"] != zn["KS_p1"]).sum()))
def rec(z, k): return dict(LT=z["LT_p1"][k[1:]], RZ=z["RZ_p1"][k[1:]])
res = {}
for name, z in (("old", zo), ("new", zn)):
    st = z["status_p1"]; n = big = nu = bigu = 0; worst = []
    for ia in range(29, 43):
        for j in range(st.shape[1]):
            for il in range(2):
                for kf in range(13, 22):
                    a, b = (1, ia, j, kf, il), (1, ia, j, kf + 1, il)
                    if st[a[1:]] != 0 or st[b[1:]] != 0 or not (rng_nodes[a[1:]] or rng_nodes[b[1:]]): continue
                    e = V.nb_err(rec(z, a), a, rec(z, b), b)
                    if und[a[1:]] or und[b[1:]]: nu += 1; bigu += e > V.TOL
                    else:
                        n += 1; big += e > V.TOL
                        if e > V.TOL: worst.append((round(e, 3), a))
    res[name] = worst
    print("(2) %s: pairs touching the problem range, no undetermined node: %d, >0.005: %d | with an undetermined node: %d, >0.005: %d" % (name, n, big, nu, bigu))
import collections
print("    new: mismatching pairs by alpha idx", sorted(collections.Counter(a[1] for e, a in res["new"]).items()))
# a node (not undetermined) that mismatches BOTH neighbours in the new table
bad = collections.Counter()
for e, a in res["new"]: bad[a] += 1; bad[a[:3] + (a[3] + 1, a[4])] += 1
print("    new: determined nodes mismatching both f-neighbours:", sum(1 for k, c in bad.items() if c == 2 and rng_nodes[k[1:]]))
to, tn = R8.load_table(OLD), R8.load_table(NEW)
rng = np.random.default_rng(85); n = 200000
M = np.exp(rng.uniform(np.log(1.5), np.log(250), n)); c0 = rng.uniform(0, 0.999, n); T = np.exp(rng.uniform(np.log(1e5), np.log(1.4e10), n)); mu = np.exp(rng.uniform(np.log(1e-13), np.log(1e-11), n)); f = 10 ** rng.uniform(11.25, 20.5, n)
a = sr.alpha_of(M, mu); m = np.flatnonzero((a >= R8.A_NODES[0]) & (a <= R8.A_NODES[-1]))
co, vo, po, _, _ = R8.lookup8(to, T[m], a[m], c0[m], f[m], M[m], mu[m]); cn, vn, pn, _, _ = R8.lookup8(tn, T[m], a[m], c0[m], f[m], M[m], mu[m])
d = np.abs(cn - co); ch = d > 0
inr = (po == 1) & (a[m] >= R8.A_NODES[28]) & (a[m] <= R8.A_NODES[43]) & (np.log10(f[m]) <= 13.5)
print("(3) random lookups %d: validity changed %d; value changed %d (%.2f%%), all inside the cube around the problem range: %s; max change %.3f; changed by >0.005: %d, >0.03: %d" % (len(m), (vo != vn).sum(), ch.sum(), 100 * ch.mean(), bool(np.all(inr[ch])), d.max(), (d > .005).sum(), (d > .03).sum()))
