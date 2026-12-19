"""E85: 問題の範囲(区分 1、log10 f <= 13.25、手を入れた解き方の 3,356 節)の節ごとの判定。規則は e82_notes.md「節の判定の規則」。

票: N = QSS なし(wmprod9)、Q = QSS あり(T = 解き直し wmprod8、O = もとの表。合わせて 1 票)、B = f の両隣(縮尺則でつないだ値)。
  1. 元の解き方の答え X があれば採用。
  2. N があり、T か O と合う → N を採用(N+Q)。合わなくても、隣と合う → N を採用(N+B)。
  3. それ以外で、T か O が隣と合う → それを採用(Q+B)。T と O が互いに違い、どちらも隣と合うときは未確定。
  4. どれでもなければ未確定。
「合う」は履歴全体の |dchi| の最大 <= 0.005。質量が初めより増えた解、上限で止まった解は票に入れない。
隣の値は、その節のいちばん確かな 1 つ: 元の解き方で解けた表の値 > N > T > O。隣は f の番号 ±1(13〜22 の中)。
隣の票は「両隣とも合う」ときだけ数える(境目では片方の隣がどちらの側とも合うため。e85_vote_check.py)。E85_STRICT=0 で、片方でよいもとの規則。
実行(research/calc から): [E85_STRICT=0] ~/miniforge3/bin/python3 e85_vote.py  → out/work/e85_vote[_loose].npz
"""
import collections
import os
import re

import numpy as np

import e83_scaling as S
import e84_compare as C
import reftab8 as R
import wmtab

TOL = 0.005
EDGE = os.environ.get("E85_EDGE", "1") == "1"        # 端の節(隣が片側だけ)は、同じ側の 2 つ先も隣に数える(2026-12-18、ユーザー「その案でいく」)
KMIN = int(os.environ.get("E85_KMIN", "13"))          # 隣に使う f の番号の下限(12 にすると log10 f = 11.0 の節も使う。試し)
STRICT = os.environ.get("E85_STRICT", "1") == "1"      # 既定は厳しい版(2026-12-18、ユーザー「厳しくする」)


def massgain(d, k):
    fn = "out/work/%s/logs/p1_a%d_s%d_f%d_m%d.log" % ((d,) + k[1:])
    if not os.path.exists(fn):
        return False
    s = open(fn, errors="replace").read()
    m = re.search(r"Final:\s+t=\S+\s+spin=(\S+)\s+massB=(\S+)", s)
    return bool(m) and float(m.group(2)) / float(re.search(r"MassBH\s+=\s+([\d.e+-]+)", s).group(1)) - 1 > 1e-6


def hist(r, k):
    return C.hist(r, k)


def nb_err(ra, ka, rb, kb):
    """節 ka の解 ra と、隣 kb の解 rb を縮尺則でつないだ値の差。"""
    lo, hi, rl, rh = (ka, kb, ra, rb) if ka[3] < kb[3] else (kb, ka, rb, ra)
    n = hi[3] - lo[3]
    _, sig, _, _, cs, _ = R.node_params(*lo)
    c = S.chi_of(S.b_of(rl["LT"], rl["RZ"], S.LQ), 1, sig, cs)
    sh = np.array([S.chi_of(S.b_of(rh["LT"], rh["RZ"], S.LQ - .5 * n + s), 1, sig, cs) for s in np.linspace(-S.TOL, S.TOL, 9)])
    return float(np.abs(sh - c).min(0).max())


def decide(k, cand, nbrs, strict=None):
    """cand: dict(X, N, T, O のうち使えるもの -> 解)。nbrs: [(隣の節, 解)]。戻り値 (採用した票の名前 or None, 理由)。"""
    d = lambda a, b: float(np.abs(hist(cand[a], k) - hist(cand[b], k)).max())
    strict = STRICT if strict is None else strict     # strict: 隣の票は、両隣(2 つとも)と合うときだけ数える
    nb = lambda a: (len(nbrs) == 2 and all(nb_err(cand[a], k, r, kb) <= TOL for kb, r in nbrs)) if strict else any(nb_err(cand[a], k, r, kb) <= TOL for kb, r in nbrs)
    if "X" in cand:
        return "X", "orig"
    if "N" in cand:
        if any(q in cand and d("N", q) <= TOL for q in "TO"):
            return "N", "N+Q"
        if nb("N"):
            return "N", "N+B"
    q = [a for a in "TO" if a in cand and nb(a)]
    if len(q) == 2 and d("T", "O") > TOL:
        return None, "Q split"
    if q:
        return q[0], "Q+B"
    return None, "no pair" if nbrs else "no neighbour"


def main():
    z0 = np.load(C.TAB); z = {k: z0[k] for k in ("LT_p1", "RZ_p1", "status_p1", "tau_valid_p1")}
    mod = S.modified(); t8 = C.load("wmprod8"); t9 = C.load("wmprod9")
    bad8 = {k for k in t8 if t8[k]["status"] == 0 and massgain("wmprod8", k)}
    bad9 = {k for k in t9 if t9[k]["status"] == 0 and massgain("wmprod9", k)}
    print("wmprod9: records %d solved %d capped %d mass gain %d | wmprod8 mass gain %d" % (len(t9), sum(r["status"] == 0 for r in t9.values()), sum(r["status"] != 0 for r in t9.values()), len(bad9), len(bad8)))
    X = {}
    for n in os.listdir("out/work/wm_origlong"):
        if n.startswith("p1_") and "Success" in open("out/work/wm_origlong/%s/run.log" % n, errors="replace").read():
            a = n.split("_"); k = (1,) + tuple(int(x[1:]) for x in a[1:])
            X[k] = wmtab.node_record(k, "out/work/wm_origlong/" + n)
    def cands(k):
        c = {}
        if k in X: c["X"] = X[k]
        if k in t9 and t9[k]["status"] == 0 and k not in bad9: c["N"] = t9[k]
        if k in t8 and t8[k]["status"] == 0 and k not in bad8: c["T"] = t8[k]
        if z["status_p1"][k[1:]] == 0: c["O"] = C.tabrec(z, k)
        return c
    def best(k):
        if not (KMIN <= k[3] <= 22): return None
        if k not in mod: return C.tabrec(z, k) if z["status_p1"][k[1:]] == 0 else None
        c = cands(k)
        return next((c[a] for a in "XNTO" if a in c), None)
    out = {}; why = collections.Counter(); bya = collections.defaultdict(collections.Counter)
    for k in sorted(t8):
        nbrs = [(kb, r) for kb in (k[:3] + (k[3] - 1, k[4]), k[:3] + (k[3] + 1, k[4])) for r in [best(kb)] if r is not None]
        if EDGE and len(nbrs) == 1:              # 端の節(片側の隣が解けていない): 解けている側の 2 つ先も隣に数える
            n = nbrs[0][0][3] - k[3]; kb = k[:3] + (k[3] + 2 * n, k[4]); r = best(kb)
            if r is not None: nbrs.append((kb, r))
        a, w = decide(k, cands(k), nbrs)
        out[k] = (a, w); why[w] += 1; bya[k[1]]["adopt" if a else "undetermined"] += 1; bya[k[1]][w] += 1
    n = len(out); und = sum(1 for a, w in out.values() if a is None)
    print("nodes %d adopted %d (%.1f%%) undetermined %d (%.1f%%)" % (n, n - und, 100 * (n - und) / n, und, 100 * und / n))
    print("reasons", dict(why))
    print("adopted value differs from current table by >0.005:", sum(1 for k, (a, w) in out.items() if a and a != "O" and float(np.abs(hist(cands(k)[a], k) - hist(C.tabrec(z, k), k)).max()) > TOL))
    for ia in sorted(bya): print("a idx %d" % ia, dict(bya[ia]))
    ks = sorted(out)
    np.savez("out/work/e85_vote%s.npz" % (("" if STRICT else "_loose") + ("" if EDGE else "_noedge") + ("_k%d" % KMIN if KMIN != 13 else "")), key=np.array(ks), pick=np.array([out[k][0] or "-" for k in ks]), why=np.array([out[k][1] for k in ks]))


if __name__ == "__main__":
    main()
