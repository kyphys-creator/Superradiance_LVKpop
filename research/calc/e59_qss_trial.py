"""E59: 公開コードの写しに足した「つり合いの条件で進める切り替え」の試し(2026-12-06、ユーザー「1 節で試す」)。

写し(git に入れない): Refs/code/wm_qss/src(NL_AVG=1 と NL_QSS=1 で入る)。実行の記録は out/work/wm_qss1(git に入れない)。
  log <run.log> [名前]                : つり合いの区間の数・歩の数・終わった理由・仲間入りした準位・届いた時刻とスピン・平均の跳びの数
  cmp <つり合いの run.log> <平均だけの run.log> : 記録の行(時刻・スピン・質量)を拾い、共通の時刻の範囲でスピンと質量の変化を比べる
終わりまで届いた出力と自前のコード・平均の版との比べは e58_avg_trial.py の owncmp・convraw を使う(出力は out/e58.json)。
出力は out/e59.json。実行: research/calc から。公開コードの値は写さない。
"""
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
F = r"([0-9.eE+-]+)"


def _save(name, res):
    p = os.path.join(OUT, "e59.json")
    d = json.load(open(p)) if os.path.exists(p) else {}
    d[name] = res
    json.dump(d, open(p, "w"), indent=1, ensure_ascii=False)


def points(txt):
    """記録の行から (時刻 [yr], スピン, 質量) を拾う: つり合いの始まり・歩・終わりと、平均の跳びの出発点。"""
    pts = []
    for m in re.finditer(r"qss (?:start \d+|step \d+|end \d+): t = " + F + r".*?spin " + F + r"\s+M " + F, txt):
        pts.append((float(m.group(1)), float(m.group(2)), float(m.group(3)), "qss"))
    for m in re.finditer(r"avg jump \d+: t " + F + r" -> " + F + r".*?spin " + F + r" -> " + F + r"\s+M " + F + r" -> " + F, txt):
        pts.append((float(m.group(1)), float(m.group(3)), float(m.group(5)), "avg"))
    pts.sort()
    return pts


def part_log(lg, name=None):
    txt = open(lg, errors="replace").read()
    st = re.search(r"Resume from t=" + F, txt)
    starts = [float(x) for x in re.findall(r"qss start \d+: t = " + F, txt)]
    ends = [(float(a), int(b), c) for a, b, c in re.findall(r"qss end \d+: t = " + F + r"\s+after (\d+) steps \((.*?)\)\s+spin", txt)]
    joins = [(a, float(b)) for a, b in re.findall(r"qss: (\S+) joins at t = " + F, txt)]
    steps = [(int(a), float(b), float(c)) for a, b, c in re.findall(r"qss step (\d+): t = " + F + r"\s+dt " + F, txt)]
    fin = re.search(r"Final:\s+t=(\S+)\s+spin=(\S+)\s+massB=(\S+)", txt)
    ret = re.search(r"solver retcode: (\w+)\s+t_end = (\S+) of (\S+)\s+\[setup (\S+) s, integration (\S+) s", txt)
    tmax = re.search(r"tau_max=" + F, txt)
    pts = points(txt)
    res = dict(log=lg, resume_t_yr=float(st.group(1)) if st else None, t_max_yr=float(tmax.group(1).rstrip(")")) if tmax else None,
               qss_stretches=len(starts), qss_start_yr=starts, qss_end=[dict(t_yr=a, steps=b, why=c) for a, b, c in ends],
               qss_steps_in_finished_stretches=sum(b for _, b, _ in ends), qss_last_step=dict(n=steps[-1][0], t_yr=steps[-1][1], dt_yr=steps[-1][2]) if steps else None,
               joins=[dict(level=a, t_yr=b) for a, b in joins], no_balance=txt.count("qss: no balance point at"),
               avg_jumps=txt.count("avg jump"), avg_rejected=txt.count("avg reject"),
               last_point=dict(t_yr=pts[-1][0], spin=pts[-1][1], mass=pts[-1][2]) if pts else None, first_point=dict(t_yr=pts[0][0], spin=pts[0][1], mass=pts[0][2]) if pts else None,
               retcode=ret.group(1) if ret else None, integration_s=float(ret.group(5)) if ret else None,
               final_t_yr=float(fin.group(1)) if fin else None, final_spin=float(fin.group(2)) if fin else None, final_mass=float(fin.group(3)) if fin else None)
    _save("log_" + (name or "_".join(os.path.normpath(lg).split(os.sep)[-3:-1])), res)
    print(json.dumps(res, indent=1, ensure_ascii=False))


def part_cmp(lq, la):
    pq, pa = points(open(lq, errors="replace").read()), points(open(la, errors="replace").read())
    tq, ta = np.array([p[0] for p in pq]), np.array([p[0] for p in pa])
    lo, hi = max(tq[0], ta[0]), min(tq[-1], ta[-1])
    rows = []
    for i, name in ((1, "spin"), (2, "mass")):
        yq, ya = np.array([p[i] for p in pq]), np.array([p[i] for p in pa])
        y0 = yq[0]
        tg = np.array([t for t in tq if lo <= t <= hi])          # つり合いの記録の時刻で比べる(平均の側を ln t で内挿)
        a_on = np.interp(np.log(tg), np.log(ta), ya)
        q_on = np.interp(np.log(tg), np.log(tq), yq)
        d = q_on - a_on
        k = int(np.abs(d).argmax())
        rows.append(dict(quantity=name, start=float(y0), points=int(len(tg)), t_lo_yr=float(lo), t_hi_yr=float(hi), change_at_hi_qss=float(q_on[-1] - y0), change_at_hi_avg=float(a_on[-1] - y0),
                         diff_at_hi=float(d[-1]), diff_at_hi_over_change=float(d[-1] / (a_on[-1] - y0)), diff_max=float(np.abs(d).max()), diff_max_at_yr=float(tg[k]),
                         diff_max_over_change_there=float(abs(d[k]) / abs(a_on[k] - y0)) if a_on[k] != y0 else None))
    res = dict(qss_log=lq, avg_log=la, qss_points=len(pq), avg_points=len(pa), rows=rows)
    _save("cmp", res)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "log":
        part_log(a[1], a[2] if len(a) > 2 else None)
    elif a and a[0] == "cmp":
        part_cmp(a[1], a[2])
    else:
        print(__doc__)
