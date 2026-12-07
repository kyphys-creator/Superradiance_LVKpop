"""E60: つり合いの条件で進める解法(E59)で歩幅が縮んだ原因の調べと、直したあとの流し直し(2026-12-06、ユーザー「原因を調べる」)。

写し(git に入れない): Refs/code/wm_qss/src。実行は out/work/wm_qss2(git に入れない)。
  log <run.log>                          : つり合いの区間・歩の数・歩幅を縮めた回数(予測 / 誤差 / 修正)・仲間入りした準位・終わりの値
  cmp <つり合いの出力のフォルダ> <平均だけの run.log> : つり合いの解法の出力(ファイル)を、平均の跳びだけの実行の記録の点と比べる
出力は out/e60.json。実行: research/calc から。公開コードの値は写さない。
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
from e59_qss_trial import F, points  # noqa: E402


def _save(name, res):
    p = os.path.join(OUT, "e60.json")
    d = json.load(open(p)) if os.path.exists(p) else {}
    d[name] = res
    json.dump(d, open(p, "w"), indent=1, ensure_ascii=False)


def part_log(lg):
    txt = open(lg, errors="replace").read()
    starts = [float(x) for x in re.findall(r"qss start \d+: t = " + F, txt)]
    ends = re.findall(r"qss end \d+: t = " + F + r"\s+after (\d+) steps \((.*?)\)\s+spin.*?cuts \[(\d+), (\d+), (\d+)\]", txt)
    joins = [dict(level=a, t_yr=float(b)) for a, b in re.findall(r"qss: (\S+) joins at t = " + F, txt)]
    fin = re.search(r"Final:\s+t=(\S+)\s+spin=(\S+)\s+massB=(\S+)", txt)
    ret = re.search(r"solver retcode: (\w+)\s+t_end = (\S+) of (\S+)\s+\[setup (\S+) s, integration (\S+) s", txt)
    eig = [float(x) for x in re.findall(r"max Re eig " + F, txt)]
    res = dict(log=lg, stretches=[dict(start_yr=s, end_yr=float(e[0]), steps=int(e[1]), why=e[2], cuts_predictor=int(e[3]), cuts_error=int(e[4]), cuts_corrector=int(e[5])) for s, e in zip(starts, ends)],
               qss_steps=sum(int(e[1]) for e in ends), joins=joins, no_balance=txt.count("qss: no balance point at"), avg_jumps=txt.count("avg jump"), avg_rejected=txt.count("avg reject"),
               max_re_eig_printed=eig, retcode=ret.group(1) if ret else None, t_end_yr=float(ret.group(2)) if ret else None, t_max_yr=float(ret.group(3)) if ret else None,
               integration_s=float(ret.group(5)) if ret else None, final_spin=float(fin.group(2)) if fin else None, final_mass=float(fin.group(3)) if fin else None)
    _save("log", res)
    print(json.dumps(res, indent=1, ensure_ascii=False))


def part_cmp(dq, la):
    t, S, chi, M, modes = read_wm(dq)
    pa = points(open(la, errors="replace").read())
    ta = np.array([p[0] for p in pa])
    m = t > 0
    rows = []
    for i, (name, y) in enumerate((("spin", chi), ("mass", M))):
        ya = np.array([p[i + 1] for p in pa])
        y0 = ya[0]
        q = np.interp(np.log(ta), np.log(t[m]), y[m])
        d = q - ya
        k = int(np.abs(d).argmax())
        rows.append(dict(quantity=name, start=float(y0), points=int(len(ta)), t_lo_yr=float(ta[0]), t_hi_yr=float(ta[-1]), change_avg=float(ya[-1] - y0), change_qss=float(q[-1] - y0),
                         diff_at_hi=float(d[-1]), diff_at_hi_over_change=float(d[-1] / (ya[-1] - y0)), diff_max=float(np.abs(d).max()), diff_max_at_yr=float(ta[k])))
    res = dict(qss_dir=dq, avg_log=la, qss_saved_points=int(m.sum()), qss_final_spin=float(chi[m][-1]), qss_final_mass=float(M[m][-1]), rows=rows)
    _save("cmp", res)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "log":
        part_log(a[1])
    elif a and a[0] == "cmp":
        part_cmp(a[1], a[2])
    else:
        print(__doc__)
