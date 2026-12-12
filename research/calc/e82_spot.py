"""E82(続き): 見本の 51 節での正しさの確かめ(E62・E63 と同じ設定: NL_AVG_FP=1 NL_QSS_MAXSTEP=30 NL_QSS_SETTLE=800、out/work/wm_qss_wall_spot)。
(1) つり合いの点が収束し、窓の中で準位が振動している所(ln<N> − <ln N> >= 1e-3、E63 と同じ下限)で、BH の率の比(つり合いの点 / 振動の平均)を集める。
(2) 振動を育て直しながら進んだこの実行と、つり合いをそのまま使った実行(out/work/wm_qss_wall)で、同じ時刻でのスピンの差を出す。
出力は out/e82_spot.json。実行: research/calc から `python3 e82_spot.py`。公開コードの値は写さない。
"""
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e82_qss_wall as E  # noqa: E402
import reftab8 as R  # noqa: E402
from e59_qss_trial import F  # noqa: E402

OSC_MIN = 1e-3
TAG = {-2: "m2", -1: "m1", 0: "p0", 1: "p1"}


def windows(lg):
    txt = open(lg, errors="replace").read()
    rows = []
    for blk in re.split(r"(?=avg fp: t = )", txt)[1:]:
        m0 = re.match(r"avg fp: t = " + F + r"\s+window " + F + r" yr\s+converged (\w+) after (\d+) iterations", blk)
        ma = re.search(r"d ln a/dt\s+cycle mean (\S+)\s+fixed point (\S+)\s+ratio (\S+)", blk)
        mm = re.search(r"d ln M/dt\s+cycle mean (\S+)\s+fixed point (\S+)\s+ratio (\S+)", blk)
        if not (m0 and ma and mm):
            continue
        jen = [float(x) - float(y) for x, y in re.findall(r"avg fp: level \S+\s+ln<N> (\S+)\s+<ln N> (\S+)", blk)]
        rows.append(dict(t=float(m0.group(1)), conv=m0.group(3) == "true", ra=float(ma.group(3)), rm=float(mm.group(3)), osc=max(jen) if jen else 0.0))
    m = re.search(r"qss: (\d+) stretches, (\d+) steps", txt)
    return rows, (int(m.group(1)), int(m.group(2))) if m else (0, 0), txt.count("avg jump"), txt.count("qss hand-back failed")


def spin_diff(k, a, b):
    """同じ時刻でのスピンの差(b の準位の時刻で、a の包絡のスピンを補間)。"""
    x, y = np.asarray(a["LT"], float), np.asarray(b["LT"], float)
    c = np.isfinite(x) & np.isfinite(y) & (R.P8 > 0)
    if c.sum() < 2:
        return None, None, int(c.sum())
    al, sig, f, M, cs, chi0 = R.node_params(*k)
    cn = R.chi_of_w(R.w_of_b(np.interp(y[c], x[c], R.P8[c]), k[0], sig), cs)
    co = R.chi_of_w(R.w_of_b(R.P8[c], k[0], sig), cs)
    return float(np.abs(cn - co).max()), float(chi0 - co.min()), int(c.sum())


def main(spot="out/work/wm_qss_wall_spot", ref="out/work/wm_qss_wall"):
    a, b = E.load(spot), E.load(ref)
    rows = []
    for k in sorted(a):
        w, (ns, nq), nj, nfail = windows(os.path.join(spot, "logs", "%s_a%d_s%d_f%d_m%d.log" % (TAG[k[0]], k[1], k[2], k[3], k[4])))
        good = [x for x in w if x["conv"] and x["osc"] >= OSC_MIN]
        d, moved, n = spin_diff(k, a[k], b[k])
        rows.append(dict(key=list(k), status=a[k]["status"], reason=a[k]["reason"], secs=a[k]["secs"], status_ref=b[k]["status"], stretches=ns, qss_steps=nq, avg_jumps=nj, handback_failed=nfail,
                         n_windows=len(w), n_conv=sum(x["conv"] for x in w), n_good=len(good),
                         ra=[x["ra"] for x in good], rm=[x["rm"] for x in good], dchi=d, moved=moved, n_lt=n))
    ra = np.array([x for r in rows for x in r["ra"]])
    rm = np.array([x for r in rows for x in r["rm"]])
    both = [r for r in rows if r["status"] == 0 and r["status_ref"] == 0 and r["dchi"] is not None]
    res = dict(n=len(rows), solved=sum(r["status"] == 0 for r in rows), solved_ref=sum(r["status_ref"] == 0 for r in rows),
               windows=int(sum(r["n_windows"] for r in rows)), converged=int(sum(r["n_conv"] for r in rows)), good=int(len(ra)), nodes_with_good=sum(r["n_good"] > 0 for r in rows),
               dlna=dict(min=float(ra.min()), max=float(ra.max()), within_1pct=int((abs(ra - 1) <= 0.01).sum()), within_3pct=int((abs(ra - 1) <= 0.03).sum()), within_7pct=int((abs(ra - 1) <= 0.07).sum())),
               dlnM=dict(min=float(rm.min()), max=float(rm.max()), within_1pct=int((abs(rm - 1) <= 0.01).sum()), within_3pct=int((abs(rm - 1) <= 0.03).sum())),
               both_solved=len(both), dchi_max=max(r["dchi"] for r in both), handback_failed=sum(r["handback_failed"] for r in rows), rows=rows)
    json.dump(res, open(os.path.join(HERE, "out", "e82_spot.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))
    for r in rows:
        print(r["key"], r["status"], r["reason"], "%.0f s" % r["secs"], "qss %d/%d jumps %d" % (r["stretches"], r["qss_steps"], r["avg_jumps"]), "win %d conv %d good %d" % (r["n_windows"], r["n_conv"], r["n_good"]),
              ("dlna %.3f-%.3f dlnM %.3f-%.3f" % (min(r["ra"]), max(r["ra"]), min(r["rm"]), max(r["rm"]))) if r["ra"] else "-",
              "dchi %s moved %s" % ("%.2g" % r["dchi"] if r["dchi"] is not None else "-", "%.3g" % r["moved"] if r["moved"] is not None else "-"))


if __name__ == "__main__":
    main(*sys.argv[1:])
