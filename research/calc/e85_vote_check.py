"""E85: 判定の規則(e85_vote.py)の確かめ。元の解き方の答えが表にある 28 節(e85_truth_nodes.npy)で、その答えを伏せて規則を当て、
採用した値が答えと合うかを見る。T = 手を入れた解き方 tight(wm_truth)、N = QSS なし(wm_noqss か wm_fix/noqss)、隣は本番と同じ。
(a) N も使う場合、(b) N がない場合(Q+B だけ)。実行(research/calc から): ~/miniforge3/bin/python3 e85_vote_check.py"""
import collections, os
import numpy as np
import e83_scaling as S, e84_compare as C, wmtab
import e85_vote as V

z0 = np.load(C.TAB); z = {k: z0[k] for k in ("LT_p1", "RZ_p1", "status_p1", "tau_valid_p1")}
mod = S.modified(); t8 = C.load("wmprod8"); t9 = C.load("wmprod9")
def run(d, k):
    p = "out/work/%s/%s" % (d, wmtab.node_tag(k))
    if not os.path.isfile(p + "/run.log") or "Success" not in open(p + "/run.log", errors="replace").read(): return None
    r = wmtab.node_record(k, p); return r if r["status"] == 0 else None
def best(k):
    if not (V.KMIN <= k[3] <= 22): return None
    if k not in mod: return C.tabrec(z, k) if z["status_p1"][k[1:]] == 0 else None
    for t in (t9, t8):
        if k in t and t[k]["status"] == 0: return t[k]
    return C.tabrec(z, k)
res = {"a": collections.Counter(), "b": collections.Counter()}
for k in [tuple(int(x) for x in k) for k in np.load("out/work/e85_truth_nodes.npy")]:
    truth = C.tabrec(z, k); T = run("wm_truth", k); N = run("wm_noqss", k) or run("wm_fix/noqss", k)
    nbrs = [(kb, r) for kb in (k[:3] + (k[3] - 1, k[4]), k[:3] + (k[3] + 1, k[4])) for r in [best(kb)] if r is not None]
    if V.EDGE and len(nbrs) == 1:
        n = nbrs[0][0][3] - k[3]; kb = k[:3] + (k[3] + 2 * n, k[4]); r = best(kb)
        if r is not None: nbrs.append((kb, r))
    line = [str(k), "nbrs %d(%s)" % (len(nbrs), "".join("u" if kb not in mod else "m" for kb, _ in nbrs))]
    for tag, cand in (("a", {n: r for n, r in (("N", N), ("T", T)) if r is not None}), ("b", {"T": T} if T is not None else {})):
        if not cand: line.append(tag + ": no candidate"); res[tag]["no candidate"] += 1; continue
        a, w = V.decide(k, cand, nbrs)
        if a is None: v = "undetermined"
        else: v = "right" if float(np.abs(C.hist(cand[a], k) - C.hist(truth, k)).max()) <= V.TOL else "WRONG"
        res[tag][v] += 1; line.append("%s: %s (%s)" % (tag, v, w))
    print("  ".join(line))
print("(a) with N:", dict(res["a"])); print("(b) Q+B only:", dict(res["b"]))
