"""E62: つり合いの解法の正しさの確かめ。道の途中で Radau に戻して振動を育て直し、振動の平均とつり合いの点の BH の率を比べる
(2026-12-06、ユーザー「正しさを確かめる」「直して流し直す」)。

実行は out/work/wm_qss_spot(1 回目)と out/work/wm_qss_spot2(2 回目、振動を育て直す手を入れた版)。git に入れない。
  spot <run.log> <名前> [つり合いだけの実行の出力のフォルダ] : 比べた場所ごとの比、区間の数、終わりの値。フォルダを渡すと終わりのスピン・質量の差も出す
  track <1 回目の run.log> <つり合いだけの実行の出力のフォルダ> <名前> : ふつうの解法がつり合いの点から進んだ先の値を、同じ時刻で比べる
出力は out/e62.json。実行: research/calc から。公開コードの値は写さない。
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


def part_spot(lg, name, dref=None, out="e62.json"):
    txt = open(lg, errors="replace").read()
    rows = []
    for blk in re.split(r"(?=avg fp: t = )", txt)[1:]:
        m0 = re.match(r"avg fp: t = " + F + r"\s+window " + F + r" yr\s+converged (\w+) after (\d+) iterations, residual " + F + r" /yr \(rate scale " + F + r"\)\s+active (\d+)", blk)
        ma = re.search(r"d ln a/dt\s+cycle mean (\S+)\s+fixed point (\S+)\s+ratio (\S+)", blk)
        mm = re.search(r"d ln M/dt\s+cycle mean (\S+)\s+fixed point (\S+)\s+ratio (\S+)", blk)
        me = re.search(r"largest real part: (\S+) ([+-]) (\S+)im /yr", blk)
        if not (m0 and ma and mm):
            continue
        jen = [float(x) - float(y) for x, y in re.findall(r"avg fp: level \S+\s+ln<N> (\S+)\s+<ln N> (\S+)", blk)]
        rows.append(dict(t_yr=float(m0.group(1)), window_yr=float(m0.group(2)), converged=m0.group(3) == "true", active=int(m0.group(7)),
                         dlna_ratio=float(ma.group(3)), dlnM_ratio=float(mm.group(3)), eig_re=float(me.group(1)) if me else None, eig_im=float(me.group(3)) if me else None,
                         osc_size=max(jen) if jen else None))
    ends = re.findall(r"qss end \d+: t = " + F + r"\s+after (\d+) steps \((.*?)\)\s+spin", txt)
    why = {}
    for _, _, w in ends:
        w = "no balance point" if w.startswith("no balance point") else w
        why[w] = why.get(w, 0) + 1
    fin = re.search(r"Final:\s+t=(\S+)\s+spin=(\S+)\s+massB=(\S+)", txt)
    ret = re.search(r"solver retcode: (\w+)\s+t_end = (\S+) of (\S+)\s+\[setup (\S+) s, integration (\S+) s", txt)
    st = re.search(r"Resuming with overridden u0 at t_start=" + F + r"\s+spin=" + F + r"\s+mass=" + F, txt)
    ra = np.array([r["dlna_ratio"] for r in rows])
    rm = np.array([r["dlnM_ratio"] for r in rows])
    res = dict(log=lg, checkpoints=rows, n_checkpoints=len(rows), dlna_ratio_min=float(ra.min()), dlna_ratio_max=float(ra.max()), dlnM_ratio_min=float(rm.min()), dlnM_ratio_max=float(rm.max()),
               n_dlna_within_1pct=int((np.abs(ra - 1) <= 0.0105).sum()), n_ratio_trivial=int((np.abs(ra - 1) < 1e-4).sum()),
               stretches=len(ends), qss_steps=sum(int(e[1]) for e in ends), stretch_end_why=why, spot_kicks=txt.count("qss spot check:"), handback_failed=txt.count("qss hand-back failed"),
               avg_jumps=txt.count("avg jump"), retcode=ret.group(1) if ret else None, t_end_yr=float(ret.group(2)) if ret else None, t_max_yr=float(ret.group(3)) if ret else None,
               integration_s=float(ret.group(5)) if ret else None, final_spin=float(fin.group(2)) if fin else None, final_mass=float(fin.group(3)) if fin else None,
               start_spin=float(st.group(2)) if st else None, start_mass=float(st.group(3)) if st else None)
    if dref:
        t, S, chi, M, modes = read_wm(dref)
        m = t > 0
        if res["t_end_yr"] and abs(t[m][-1] / res["t_end_yr"] - 1) < 1e-9:
            res["ref_dir"] = dref
            res["ref_final_spin"], res["ref_final_mass"] = float(chi[m][-1]), float(M[m][-1])
            res["final_spin_diff"] = res["final_spin"] - res["ref_final_spin"]
            res["final_spin_diff_over_change"] = res["final_spin_diff"] / (res["ref_final_spin"] - res["start_spin"])
            res["final_mass_diff"] = res["final_mass"] - res["ref_final_mass"]
            res["final_mass_diff_over_change"] = res["final_mass_diff"] / (res["ref_final_mass"] - res["start_mass"])
    p = os.path.join(OUT, out)
    d = json.load(open(p)) if os.path.exists(p) else {}
    d[name] = res
    json.dump(d, open(p, "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in res.items() if k != "checkpoints"}, indent=1, ensure_ascii=False))
    for r in rows:
        print("%.4g  win %.3g  conv %s  act %d  a %.6f  M %.6f  eig %s %s" % (r["t_yr"], r["window_yr"], r["converged"], r["active"], r["dlna_ratio"], r["dlnM_ratio"], r["eig_re"], r["eig_im"]))


def part_track(lg, dref, name):
    """1 回目の実行で、ふつうの解法がつり合いの点から進んだ先(次のつり合いの区間の始まり)のスピンと質量を、つり合いだけの実行の出力を同じ時刻に内挿した値と比べる。"""
    txt = open(lg, errors="replace").read()
    st = re.search(r"Resuming with overridden u0 at t_start=" + F + r"\s+spin=" + F + r"\s+mass=" + F, txt)
    ends = re.findall(r"qss end \d+: t = " + F + r"\s+after (\d+) steps \((.*?)\)\s+spin " + F + r"\s+M " + F, txt)
    starts = re.findall(r"qss start \d+: t = " + F + r".*?spin " + F + r"\s+M " + F, txt)
    t, S, chi, M, modes = read_wm(dref)
    m = t > 0
    t0, a0, M0 = float(ends[0][0]), float(ends[0][3]), float(ends[0][4])
    t1, a1, M1 = (float(x) for x in starts[1])
    ar, Mr = float(np.interp(np.log(t1), np.log(t[m]), chi[m])), float(np.interp(np.log(t1), np.log(t[m]), M[m]))
    s0 = float(st.group(2))
    res = dict(log=lg, ref_dir=dref, handback_t_yr=t0, handback_spin=a0, next_start_t_yr=t1, solver_spin=a1, solver_mass=M1, ref_spin_same_t=ar, ref_mass_same_t=Mr,
               spin_diff=a1 - ar, spin_diff_over_change=(a1 - ar) / (ar - s0), mass_diff=M1 - Mr, mass_diff_over_change=(M1 - Mr) / (Mr - float(st.group(3))))
    p = os.path.join(OUT, "e62.json")
    d = json.load(open(p)) if os.path.exists(p) else {}
    d[name] = res
    json.dump(d, open(p, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "spot":
        part_spot(a[1], a[2], a[3] if len(a) > 3 else None)
    elif a and a[0] == "track":
        part_track(a[1], a[2], a[3])
    else:
        print(__doc__)
