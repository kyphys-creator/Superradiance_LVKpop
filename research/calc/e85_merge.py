"""E85: 判定(e85_vote.npz)を表に入れる。もとの表 reftab8_wm_20261212.npz は変えず、新しい表 reftab8_wm_20261218.npz を作る。

- 採用した節: 選んだ解(N = QSS なし wmprod9、T = QSS ありの解き直し wmprod8、X = 元の解き方に長時間 wm_origlong、O = もとの表のまま)。
- 未確定の節: N → T → O の順で、あるものを入れる。配列 und_p1(bool、節ごと)に印を立てる(渡す版で印 5 にする材料)。
- 確定の節のうち、f の両隣のどちらとも合わない節も未確定にする(値はそのまま)。
- 曲がり KI・折れ KS は、区分 1 を作り直す(束ねるときと同じ関数)。その前に、もとの表で同じ計算が保存値と一致することを確かめる。
確かめ: 変えた節のほかはビット単位で同じ。変えた節は入れた解と同じ。
実行(research/calc から): ~/miniforge3/bin/python3 e85_merge.py
"""
import collections
import json
import os

import numpy as np

import e84_compare as C
import e85_vote as V
import reftab as R
import reftab8 as R8
import wmtab

OUT = "out/work/reftab8_wm_20261218.npz"


def main():
    z = dict(np.load(C.TAB, allow_pickle=False))
    v = np.load("out/work/e85_vote.npz")
    t8 = C.load("wmprod8"); t9 = C.load("wmprod9")
    bad8 = {k for k in t8 if t8[k]["status"] == 0 and V.massgain("wmprod8", k)}
    bad9 = {k for k in t9 if t9[k]["status"] == 0 and V.massgain("wmprod9", k)}
    axes = (np.log(z["A_NODES"]), np.log(z["S_NODES_p1"]), z["LF_NODES"])
    assert np.array_equal(R.compute_ki(z["LT_p1"], axes), z["KI_p1"]) and np.array_equal(R.compute_ks(z["LT_p1"], np.log(z["A_NODES"])), z["KS_p1"]), "KI・KS の作り方が束ねたときと違う"
    LT, RZ = z["LT_p1"].copy(), z["RZ_p1"].copy()
    und = np.zeros(z["status_p1"].shape, bool); src = collections.Counter(); changed = []
    for key, pick in zip(v["key"].tolist(), v["pick"].tolist()):
        k = tuple(key); idx = k[1:]
        assert k[0] == 1 and z["status_p1"][idx] == 0
        if pick == "-":
            und[idx] = True
            pick = "N" if (k in t9 and t9[k]["status"] == 0 and k not in bad9) else "T" if (k in t8 and t8[k]["status"] == 0 and k not in bad8) else "O"
            src["undetermined:" + pick] += 1
        else:
            src["adopted:" + pick] += 1
        if pick == "O":
            continue
        r = t9[k] if pick == "N" else t8[k] if pick == "T" else wmtab.node_record(k, "out/work/wm_origlong/" + wmtab.node_tag(k))
        assert r["status"] == 0 and r["LT"].shape == LT[idx].shape and r["RZ"].shape == RZ[idx].shape
        LT[idx], RZ[idx] = r["LT"], r["RZ"]; changed.append(idx)
    print(dict(src), "replaced", len(changed), "undetermined", int(und.sum()))
    m = np.zeros(und.shape, bool); m[tuple(np.array(changed).T)] = True
    same = lambda a, b: np.array_equal(a, b, equal_nan=True)
    assert same(LT[~m], z["LT_p1"][~m]) and same(RZ[~m], z["RZ_p1"][~m])
    nd = sum(not same(LT[i], z["LT_p1"][i]) for i in changed); print("replaced nodes whose levels really differ:", nd)
    # 確定とした節のうち、f の両隣(どちらも解けていて未確定でない)のどちらとも縮尺則で合わない節も、未確定にする
    # (2026-12-18、ユーザー「進める」。2 つの近道がそろって誤った例があるため)。値は変えない。
    st = z["status_p1"]; rec = lambda k: dict(LT=LT[k[1:]], RZ=RZ[k[1:]]); iso = []
    for key in v["key"].tolist():
        k = tuple(key)
        if und[k[1:]] or not (14 <= k[3] <= 21): continue
        nb = [k[:3] + (k[3] + n, k[4]) for n in (-1, 1)]
        if all(st[q[1:]] == 0 and not und[q[1:]] and V.nb_err(rec(k), k, rec(q), q) > V.TOL for q in nb): iso.append(k)
    for k in iso: und[k[1:]] = True
    print("determined nodes off both f-neighbours, now undetermined:", len(iso), iso)
    src["undetermined:isolated"] = len(iso)
    z["LT_p1"], z["RZ_p1"], z["und_p1"] = LT, RZ, und
    z["KI_p1"], z["KS_p1"] = R.compute_ki(LT, axes), R.compute_ks(LT, np.log(z["A_NODES"]))
    pv = json.loads(str(z["provenance"]))
    pv["e85_merge"] = dict(base=os.path.basename(C.TAB), vote="e85_vote.npz (strict, edge)", counts=dict(src), replaced=len(changed), undetermined=int(und.sum()),
                           note="secs/nfev/levels of replaced nodes are those of the base table")
    z["provenance"] = np.array(json.dumps(pv, ensure_ascii=False))
    np.savez(OUT, **z)
    print("written", OUT, os.path.getsize(OUT))


if __name__ == "__main__":
    main()
