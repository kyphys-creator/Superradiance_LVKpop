"""E85: 表(reftab8_wm_20261212)の節を、今の時点での確かめの度合いで分けて数える。
実行(research/calc から): ~/miniforge3/bin/python3 e85_trust.py"""
import collections
import numpy as np
import e83_scaling as S, e84_compare as C
z = np.load(C.TAB, allow_pickle=True)
print("n_nodes", int(z["n_nodes"]), "missing", int(z["n_missing"]), "failed", int(z["n_failed"]), "extra", int(z["n_extra"]))
mod = S.modified(); t = C.load("wmprod8"); zz = {k: z[k] for k in ("LT_p1", "RZ_p1", "status_p1", "tau_valid_p1")}
cnt = collections.Counter(); tot = 0; part = []
for p, tag in ((1, "p1"), (0, "p0"), (-1, "m1"), (-2, "m2")):
    st = z["status_" + tag]; lv = z["levels_" + tag]
    print(tag, "shape", st.shape, "status counts", dict(zip(*np.unique(st, return_counts=True))), "levels", dict(zip(*np.unique(lv, return_counts=True))))
    for idx in np.ndindex(st.shape):
        k = (p,) + idx
        if st[idx] == -1: continue                       # 表の定義域の外(節がない)
        tot += 1
        if st[idx] != 0 and k not in t: cnt["D solved only up to tau_valid (cap)"] += 1; part.append(float(z["tau_valid_" + tag][idx]))
        elif k not in mod: cnt["A unmodified solver"] += 1
        elif k not in t: cnt["B modified, outside problem range"] += 1
        elif st[idx] != 0 or t[k]["status"] != 0: cnt["C3 problem range, re-solve capped"] += 1
        elif C.dmax(t[k], C.tabrec(zz, k), k) <= 0.005: cnt["C1 problem range, re-solve agrees"] += 1
        else: cnt["C2 problem range, re-solve differs"] += 1
for k in sorted(cnt): print("%-40s %6d  %5.1f%%" % (k, cnt[k], 100 * cnt[k] / tot))
print("total", tot, "modified", len(mod))
print("in problem range but table status != 0:", sum(1 for k in t if z["status_p1"][k[1:]] != 0))
part = np.array(part); print("partial nodes tau_valid quantiles .1/.5/.9", np.quantile(part, [.1, .5, .9]), "TAU_MAX", float(z["TAU_MAX"]))
