"""E70: 時計の置き直し(NL_T_REBASE)を公開コードの写しに入れた確かめ(2026-12-07、ユーザー「時計の置き直しを入れる」)。

実行(out/work/wm_rebase、git に入れない)を読む:
  off  : E67 と同じ設定を、直した写しで、置き直しを切にして流し直したもの。E67(out/work/wm_qss_track)の出力とバイトで比べる。
  back : E69 の対照と同じ状態・同じ時刻(1.09e12 年)から、NL_AVG=1 NL_T_REBASE=1(つり合いの解法は切、上限 900 秒)。
出すもの: off と E67 の一致、back の終わり方・進んだ長さ・跳びの数、準位の ln N、スピンの傾き。
E69 の時計を書き換えた実行(out/work/wm_floor_test/shift)と、同じ経過時間でスピン・質量を比べる。
出力は out/e70.json。実行: research/calc から `python3 e70_rebase.py`。公開コードの値は写さない。
"""
import collections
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
WATCH = [(9, 5, 5), (7, 2, 2), (7, 3, 3), (4, 2, 2), (9, 8, 8), (6, 5, 5), (9, 4, 4), (11, 10, 8), (6, 5, 4), (5, 3, 3), (6, 3, 3), (4, 3, 3), (6, 4, 3)]
AFTER = [0.0, 1.0e3, 1.0e4, 3.0e4, 1.0e5, 1.0e6, 2.0e6, 2.5e6, 3.0e6, 3.3e6]
RC = r"solver retcode: (\w+)\s+t_end = (\S+) of (\S+)\s+\[setup \S+ s, integration (\S+) s, (\d+) steps, (\d+) RHS calls"


def rss_peak():
    v = [float(l.split()[-1]) for l in open(os.path.join(HERE, W, "wm_rebase", "rss.log")) if "julia_rss_GB" in l]
    return max(v)


def main():
    res = dict(rss_peak_GB_two_runs=rss_peak())
    # --- off: same bytes as E67?
    a = os.path.join(HERE, W, "wm_qss_track", NODE)
    b = os.path.join(HERE, W, "wm_rebase", "off", NODE)
    files = sorted(os.path.basename(f) for f in glob.glob(os.path.join(a, "*.dat")))
    same = {f.split("_")[0]: filecmp.cmp(os.path.join(a, f), os.path.join(b, f), shallow=False) for f in files}
    rc = [re.search(RC, open(os.path.join(d, "run.log"), errors="replace").read()) for d in (a, b)]
    res["off"] = dict(dir=os.path.join(W, "wm_rebase", "off", NODE), ref=os.path.join(W, "wm_qss_track", NODE), files=len(files), identical=same, all_identical=all(same.values()),
                      retcode=[r.group(1) for r in rc], t_end_yr=[float(r.group(2)) for r in rc], steps=[int(r.group(5)) for r in rc], rhs_calls=[int(r.group(6)) for r in rc])
    print("off:", json.dumps(res["off"], ensure_ascii=False))

    # --- back
    d = os.path.join(W, "wm_rebase", "back", NODE)
    txt = open(os.path.join(HERE, d, "run.log"), errors="replace").read()
    st = re.search(r"Resuming with overridden u0 at t_start=(\S+)\s+spin=(\S+)\s+mass=(\S+)", txt)
    r = re.search(RC, txt)
    sm = re.search(r"avg: (\d+) jumps, (\d+) rejected, (\d+) solver segments", txt)
    rb = re.search(r"rebase: (\d+) clock restarts \(dt < (\S+) \* t_local\)", txt)
    t0 = float(st.group(1))
    jumps = [(float(x[0]), float(x[1]), float(x[2]), x[3]) for x in re.findall(r"avg jump \d+: t (\S+) -> (\S+)\s+window (\S+) yr .*?limit (\S+)\s+fac", txt)]
    nojump = re.findall(r"avg: no jump at t = \S+ \(dt \S+ < 4 windows of (\S+), limit (\S+)\)", txt)
    rej = re.findall(r"avg reject: .*?level (\S+) slope", txt)
    # a rejected jump is printed too, and is followed by a jump from the same start: keep the last one from each start
    jumps = [x for k, x in enumerate(jumps) if k == len(jumps) - 1 or jumps[k + 1][0] != x[0]]
    t, S, chi, M, modes = read_wm(os.path.join(HERE, d))
    L = np.log(np.maximum(S, 1e-300))
    mm = [tuple(x[:3]) for x in modes]
    floor = float(L.min())
    el = t - t0
    idx = [1] + [min(int(np.searchsorted(el, x)), len(t) - 1) for x in AFTER[1:]] + [len(t) - 1]
    idx = sorted(set(idx))
    bk = dict(dir=d, t_start_yr=t0, spin_start=float(st.group(2)), mass_start=float(st.group(3)), retcode=r.group(1), t_end_yr=float(r.group(2)), t_max_yr=float(r.group(3)),
              advanced_yr=float(r.group(2)) - t0, remaining_yr=float(r.group(3)) - float(r.group(2)), integration_s=float(r.group(4)), steps=int(r.group(5)), rhs_calls=int(r.group(6)),
              wall=("wall-clock limit at" in txt), eps_of_t_start_yr=float(np.spacing(t0)),
              jumps_printed=int(sm.group(1)), rejected=int(sm.group(2)), segments=int(sm.group(3)), no_jump=len(nojump), clock_restarts=int(rb.group(1)), rebase_fac=float(rb.group(2)),
              jumps_kept=len(jumps), jump_len_max_yr=float(max(x[1] - x[0] for x in jumps)), jump_len_sum_yr=float(sum(x[1] - x[0] for x in jumps)), jump_len_median_yr=float(np.median([x[1] - x[0] for x in jumps])), window_median_yr=float(np.median([x[2] for x in jumps])),
              jump_limit=dict(collections.Counter(x[3] for x in jumps)), nojump_limit=dict(collections.Counter(x[1] for x in nojump)), reject_level=dict(collections.Counter(rej)),
              spin_end=float(chi[-1]), mass_end=float(M[-1]), spin_change=float(chi[-1] - chi[1]), mass_change=float(M[-1] - M[1]), floor_lnN=floor,
              after_yr=[float(el[i]) for i in idx], lnN={"-".join(map(str, q)): [float(L[mm.index(q), i]) for i in idx] for q in WATCH}, spin=[float(chi[i]) for i in idx])
    bk["spin_slope_per_yr"] = bk["spin_change"] / bk["advanced_yr"]
    bk["yr_per_wall_s"] = bk["advanced_yr"] / bk["integration_s"]
    bk["wall_days_to_end_at_this_pace"] = bk["remaining_yr"] / bk["yr_per_wall_s"] / 86400.0
    bk["spin_change_to_end_at_this_slope"] = bk["spin_slope_per_yr"] * bk["remaining_yr"]
    dl = L[:, -1] - L[:, 1]
    bk["most_moved"] = [dict(level="-".join(map(str, mm[i])), dlnN=float(dl[i]), lnN_end=float(L[i, -1])) for i in np.argsort(-np.abs(dl))[:10]]
    bk["above_m60_end"] = sorted(["-".join(map(str, mm[i])) for i in np.where(L[:, -1] > -60.0)[0]])

    # --- against the E69 run with the rewritten clock (ordinary solver), at the same elapsed time
    ds = os.path.join(HERE, W, "wm_floor_test", "shift", NODE)
    ts, Ss, chis, Ms, _ = read_wm(ds)
    t0s = float(re.search(r"Resuming with overridden u0 at t_start=(\S+)", open(os.path.join(ds, "run.log"), errors="replace").read()).group(1))
    T = float(ts[-1] - t0s)
    cb, Mb = float(np.interp(T, el[1:], chi[1:])), float(np.interp(T, el[1:], M[1:]))
    c0, M0 = float(chi[1]), float(M[1])
    kb = int(np.searchsorted(el, T))
    inj = [x for x in jumps if x[0] - t0 <= T <= x[1] - t0]
    bk["vs_e69_shift"] = dict(elapsed_yr=T, bracket_rows_yr=[float(el[kb - 1]), float(el[kb])], inside_jump=[[x[0] - t0, x[1] - t0] for x in inj], spin_change_back=cb - c0, spin_change_shift=float(chis[-1] - chis[1]), mass_change_back=Mb - M0, mass_change_shift=float(Ms[-1] - Ms[1]),
                              spin_start_diff=c0 - float(chis[1]), spin_diff=cb - float(chis[-1]), mass_diff_rel=(Mb - float(Ms[-1])) / Mb)
    res["back"] = bk
    print("\nback:", json.dumps({k: v for k, v in bk.items() if k not in ("lnN", "spin", "most_moved", "after_yr")}, ensure_ascii=False))
    print("after:   ", " ".join("%9.3g" % x for x in bk["after_yr"]))
    for q in WATCH:
        print("%-9s" % "-".join(map(str, q)), " ".join("%9.2f" % x for x in bk["lnN"]["-".join(map(str, q))]))
    for x in bk["most_moved"]:
        print("moved", x)
    json.dump(res, open(os.path.join(OUT, "e70.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
