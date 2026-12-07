"""E75: 率の係数の 1e20 の切り捨てを外して、alpha=0.418・log10 f=10.0 の節を始めから流す(2026-12-07、ユーザー「切り捨てを外して流す」)。

読むもの(git に入れない):
  out/work/wm_noguard/chk2 : 手元の写しに切り替え NL_RATE_GUARD を足したあと、既定(1e20)で E72 の s4 の状態を流し直したもの。
                             out/work/wm_955_rate/s4 の出力とバイトで比べる。
  out/work/wm_noguard/full : NL_RATE_GUARD=1e300(切り捨てなし)、NL_AVG=1 NL_QSS=1 NL_T_REBASE=1 で節を始めから。
  out/work/wm_qss_track    : 切り捨てありの同じ節(E67 の実行)。
出力は out/e75.json。実行: research/calc から `python3 e75_noguard.py`。公開コードの値は写さない。
"""
import filecmp
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out")
from e58_avg_trial import read_wm  # noqa: E402

NODE = "p0_a44_s13_f8_m1"
W = os.path.join("out", "work")
RC = r"solver retcode: (\w+)\s+t_end = (\S+) of (\S+)\s+\[setup \S+ s, integration (\S+) s, (\d+) steps, (\d+) RHS calls"
TIMES = [1.0, 1.0e2, 1.0e4, 1.0e6, 1.0e8, 1.0e10, 1.0e11, 1.0e12, 1.0895e12, 6.98747e12]


def lab(q):
    return "-".join(map(str, q))


def load(d):
    t, S, chi, M, modes = read_wm(os.path.join(HERE, d))
    return t, np.log(np.maximum(S, 1e-300)), chi, M, [tuple(x[:3]) for x in modes]


def main():
    res = {}
    # --- default setting reproduces the earlier output
    a = os.path.join(HERE, W, "wm_955_rate", "s4", NODE)
    b = os.path.join(HERE, W, "wm_noguard", "chk2", NODE)
    files = sorted(os.path.basename(f) for f in glob.glob(os.path.join(a, "*.dat")))
    same = {f.split("_")[0]: filecmp.cmp(os.path.join(a, f), os.path.join(b, f), shallow=False) for f in files}
    rc = [re.search(RC, open(os.path.join(d, "run.log"), errors="replace").read()) for d in (a, b)]
    res["default_check"] = dict(files=len(files), identical=same, all_identical=all(same.values()), steps=[int(r.group(5)) for r in rc], rhs_calls=[int(r.group(6)) for r in rc])
    print("default_check", res["default_check"])

    # --- the run without the cut
    d = os.path.join(W, "wm_noguard", "full", NODE)
    txt = open(os.path.join(HERE, d, "run.log"), errors="replace").read()
    r = re.search(RC, txt)
    z = re.search(r"sc zero report: dropped by the guard at some node (\d+)\s+zero or missing at some node (\d+)\s+off at every node (\d+)\s+off at some nodes only (\d+)", txt)
    t, L, chi, M, mm = load(d)
    tg, Lg, chig, Mg, mg = load(os.path.join(W, "wm_qss_track", NODE))
    floor = float(Lg.min())
    full = dict(dir=d, retcode=r.group(1), t_end_yr=float(r.group(2)), t_max_yr=float(r.group(3)), integration_s=float(r.group(4)), steps=int(r.group(5)), rhs_calls=int(r.group(6)),
                unstable_warning=("dt was forced below" in txt), avg_jumps=int(re.search(r"avg: (\d+) jumps", txt).group(1)), qss_stretches=int(re.search(r"qss: (\d+) stretches", txt).group(1)),
                clock_restarts=int(re.search(r"rebase: (\d+) clock restarts", txt).group(1)), guard_env=re.search(r"NL_RATE_GUARD = (\S+)", txt).group(1),
                report=dict(guard_at_some_node=int(z.group(1)), zero_or_missing_at_some_node=int(z.group(2)), off_at_every_node=int(z.group(3)), off_at_some_nodes_only=int(z.group(4))),
                spin_start=float(chi[0]), spin_end=float(chi[-1]), spin_change=float(chi[-1] - chi[0]), mass_start=float(M[0]), mass_end=float(M[-1]), rows=len(t))
    top = np.argsort(-L[:, -1])[:8]
    full["top_end"] = [dict(level=lab(mm[i]), lnN=float(L[i, -1])) for i in top]
    full["n_above_m60_end"] = int((L[:, -1] > -60.0).sum())
    # time by which the top levels are within 0.05 of their final ln N
    i0 = top[:4]
    ok = np.all(np.abs(L[i0, :] - L[i0, -1][:, None]) < 0.05, axis=0)
    k = len(t) - 1
    while k > 0 and ok[k - 1]:
        k -= 1
    full["settled_by_yr"] = float(t[k])
    full["top_drift_after_settle"] = float(np.max(np.abs(L[i0, k:] - L[i0, -1][:, None])))
    full["dt_max_yr"] = float(np.max(np.diff(t)))
    res["full"] = full
    # --- side by side with the run with the cut
    g = dict(dir=os.path.join(W, "wm_qss_track", NODE), t_end_yr=float(tg[-1]), spin_end=float(chig[-1]), spin_change=float(chig[-1] - chig[0]), mass_end=float(Mg[-1]),
             top_end_before_rearrangement=[dict(level=lab(mg[i]), lnN=float(Lg[i, -14])) for i in np.argsort(-Lg[:, -14])[:8]], n_above_m60=int((Lg[:, -14] > -60.0).sum()))
    res["with_cut"] = g
    tab = []
    for x in TIMES:
        row = dict(t_yr=x, spin_nocut=float(np.interp(x, t, chi)), mass_nocut=float(np.interp(x, t, M)))
        if x <= tg[-1]:
            row.update(spin_cut=float(np.interp(x, tg, chig)), mass_cut=float(np.interp(x, tg, Mg)))
        tab.append(row)
    res["table"] = tab
    tc = min(float(tg[-1]), float(t[-1]))
    dc = float(np.interp(tc, tg, chig) - chig[0])
    dn = float(np.interp(tc, t, chi) - chi[0])
    res["compare_at_cut_end"] = dict(t_yr=tc, spin_change_cut=dc, spin_change_nocut=dn, ratio=dc / dn, top_lnN_cut=float(Lg[:, -14].max()), top_lnN_nocut=float(L[:, -1].max()),
                                     top_gap_efolds=float(Lg[:, -14].max() - L[:, -1].max()))
    v = [float(l.split()[-1]) for l in open(os.path.join(HERE, W, "wm_noguard", "rss.log")) if "julia_rss_GB" in l]
    res["rss_peak_GB_two_runs"] = max(v)
    for k in ("full", "with_cut", "compare_at_cut_end", "rss_peak_GB_two_runs"):
        print(k, json.dumps(res[k], ensure_ascii=False))
    for row in tab:
        print(row)
    json.dump(res, open(os.path.join(OUT, "e75.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
