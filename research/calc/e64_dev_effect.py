"""E64: つり合いの率のずれ(E63 の 3--7%)が、スピンと質量にどれだけ効くか(2026-12-07、ユーザー「ずれの影響を調べる」)。

  bound : E63 の 7 節で、つり合いの区間のあいだに動いたスピン・質量の量(run.log の qss start / qss end)に、その節の収束した窓の比のずれのいちばん大きい値を掛けて、
          スピン・質量の誤差の上限の見積もりを出す(区間の中でずれがその値を超えないとしたとき)。
  borrow : 上限なしの実行(E65)で比べの窓がない節に、E63 の同じ節のずれを当てた仮の上限。
  raw <名前> <実行のフォルダ A> <実行のフォルダ B> ... : 同じ節の公開コードの出力どうしを、A を基準に BH の収束の判定(arXiv:2611.15865 の式 (26))で比べる。
出力は out/e64.json。実行: research/calc から。公開コードの値は写さない。
"""
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out")
from e58_avg_trial import read_wm  # noqa: E402
from e59_qss_trial import F  # noqa: E402


def _save(name, res):
    p = os.path.join(OUT, "e64.json")
    d = json.load(open(p)) if os.path.exists(p) else {}
    d[name] = res
    json.dump(d, open(p, "w"), indent=1, ensure_ascii=False)


def part_bound(src="e63.json", name="bound"):
    e63 = json.load(open(os.path.join(OUT, src)))
    out = {}
    for nd in sorted(k for k in e63 if k.startswith("p")):
        r = e63[nd]
        txt = open(r["log"], errors="replace").read()
        st = re.findall(r"qss start (\d+): t = " + F + r".*?spin " + F + r"\s+M " + F, txt)
        en = re.findall(r"qss end (\d+): t = " + F + r"\s+after (\d+) steps.*?spin " + F + r"\s+M " + F, txt)
        S = {int(a): (float(t), float(s), float(m)) for a, t, s, m in st}
        E = {int(a): (float(t), float(s), float(m)) for a, t, _, s, m in en}
        ds = sum(abs(E[i][1] - S[i][1]) for i in E if i in S)
        dm = sum(abs(E[i][2] - S[i][2]) for i in E if i in S)
        t, _, chi, M, _ = read_wm(os.path.dirname(r["log"]))
        c = [x for x in r["checkpoints"] if x["converged"]]
        da = max((abs(x["dlna_ratio"] - 1) for x in c), default=float("nan"))
        dM = max((abs(x["dlnM_ratio"] - 1) for x in c), default=float("nan"))
        o = dict(alpha=r["alpha"], log10f=r["log10f"], M=r["M"], reached_end=not r["wall"], stretches=len(E), spin_start=float(chi[0]), spin_end=float(chi[-1]), mass_start=float(M[0]), mass_end=float(M[-1]),
                 spin_change_total=float(chi[0] - chi[-1]), spin_change_in_qss=ds, mass_change_total=float(M[0] - M[-1]), mass_change_in_qss=dm, max_dev_spin_rate=da, max_dev_mass_rate=dM,
                 spin_err_bound=da * ds, spin_err_bound_rel=da * ds / float(chi[-1]), mass_err_bound=dM * dm, mass_err_bound_rel=dM * dm / float(M[-1]))
        out[nd] = o
        print("%s a %.3f f %.2f M %g end %s | spin %.6f -> %.6f (change %.3e, in qss %.3e = %.1f%%) dev %.4f -> err <= %.2e (rel %.2e) | mass change %.3e in qss %.3e dev %.4f -> rel err <= %.2e"
              % (nd, o["alpha"], o["log10f"], o["M"], o["reached_end"], o["spin_start"], o["spin_end"], o["spin_change_total"], ds, 100 * ds / max(o["spin_change_total"], 1e-300), da, o["spin_err_bound"],
                 o["spin_err_bound_rel"], o["mass_change_total"], dm, dM, o["mass_err_bound_rel"]))
    _save(name, out)


def part_borrow(name="bound_nocap", ref="bound"):
    """上限なしの実行で比べの窓がない節に、E63 の同じ節の比のずれの最大(と、E63 の 7 節でいちばん大きいずれ)を当てたときの、誤差の上限。別の実行のずれを借りた仮の数。"""
    d = json.load(open(os.path.join(OUT, "e64.json")))
    worst = max(v["max_dev_spin_rate"] for v in d[ref].values())
    out = {}
    for k, v in d[name].items():
        if v["max_dev_spin_rate"] == v["max_dev_spin_rate"]:
            continue
        dv = d[ref][k]["max_dev_spin_rate"]
        out[k] = dict(spin_change_in_qss=v["spin_change_in_qss"], spin_end=v["spin_end"], dev_same_node_e63=dv, bound_rel_same_node=dv * v["spin_change_in_qss"] / v["spin_end"],
                      dev_worst_e63=worst, bound_rel_worst=worst * v["spin_change_in_qss"] / v["spin_end"])
        print(k, out[k])
    _save("borrow_" + name, out)


def conv(ta, xa, tb, xb, lo, hi):
    lt = np.linspace(np.log(lo), np.log(hi), 2000)
    w = int(0.26 / (lt[1] - lt[0]))
    ya = np.interp(lt, np.log(np.maximum(ta, 1e-300)), xa)
    yb = np.interp(lt, np.log(np.maximum(tb, 1e-300)), xb)
    point = float(np.max(np.abs(ya - yb) / ya))
    shift = max(float(np.max([np.min(np.abs(x[i] - y[max(0, i - w):i + w + 1])) / x[i] for i in range(len(lt))])) for x, y in ((ya, yb), (yb, ya)))
    return point, shift, float(ya[-1]), float(yb[-1])


def part_raw(name, da, others):
    ta, _, ca, ma, _ = read_wm(da)
    rows = []
    for db in others:
        tb, _, cb, mb, _ = read_wm(db)
        lo, hi = max(ta[ta > 0][0], tb[tb > 0][0]), min(ta[-1], tb[-1])
        ps, ss, ea, eb = conv(ta, ca, tb, cb, lo, hi)
        pm, sm, fa, fb = conv(ta, ma, tb, mb, lo, hi)
        r = dict(a=da, b=db, window_yr=[float(lo), float(hi)], spin_end_a=ea, spin_end_b=eb, spin_end_reldiff=(eb - ea) / ea, spin_end_diff_over_change=(eb - ea) / (ea - float(ca[0])), spin_rel_pointwise=ps, spin_rel_shift=ss,
                 mass_end_a=fa, mass_end_b=fb, mass_end_reldiff=(fb - fa) / fa, mass_rel_pointwise=pm, mass_rel_shift=sm)
        rows.append(r)
        print("%s vs %s | to %.3e yr | spin end %.7f %.7f reldiff %.2e (of change %.2e) pointwise %.2e shift %.2e | mass end reldiff %.2e pointwise %.2e shift %.2e"
              % (os.path.relpath(da, OUT), os.path.relpath(db, OUT), hi, ea, eb, r["spin_end_reldiff"], r["spin_end_diff_over_change"], ps, ss, r["mass_end_reldiff"], pm, sm))
    _save("raw_" + name, rows)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "bound":
        part_bound(*a[1:3])
    elif a and a[0] == "borrow":
        part_borrow(*a[1:3])
    elif a and a[0] == "raw":
        part_raw(a[1], a[2], a[3:])
    else:
        print(__doc__)
