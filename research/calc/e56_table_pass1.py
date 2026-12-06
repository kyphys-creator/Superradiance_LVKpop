"""E56: 表の作り直しの 1 回目(Hoffman2、表の全部 321,300 節、D23 の設定、1 節の上限 300 秒)の結果を数える。

Hoffman2 で wmtab.py(h2/wm_submit.sh wmprod 480 12:00:00 40G 8、WMTAB_WALL=300)が作った build8_*.npz と log/ を持ち帰ったフォルダを読む。
  count <フォルダ> : 節の数、最後まで解けた節・上限に当たった節・エラー、区分・alpha・f ごとの割合、届いた mu T、本ごとの時間・CPU・メモリ
実行: research/calc から。出力: out/e56.json。公開コードの表・一覧の中身はリポジトリに写さない。
"""
import glob
import json
import os
import re
import sys
from datetime import datetime

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out")
import reftab8 as R  # noqa: E402

CPUS = 8


def read_nodes(d):
    K, S, T, C = [], [], [], []
    caps = set()
    for f in sorted(glob.glob(os.path.join(d, "build8_*.npz"))):
        z = np.load(f, allow_pickle=True)
        K.append(z["key"]), S.append(z["status"]), T.append(z["tau_valid"]), C.append(z["secs"])
        caps.add(int(z["cap"]))
    return np.concatenate(K), np.concatenate(S), np.concatenate(T), np.concatenate(C), sorted(caps), len(K)


def read_logs(d):
    rows = []
    for f in sorted(glob.glob(os.path.join(d, "log", "*.out"))):
        s = open(f, errors="replace").read()
        m0 = re.search(r"=== buildwm (\d+)/\d+ job (\S+) on (\S+) \((.*)\) julia.* start (\S+ \S+)", s)
        m1 = re.search(r"=== end (\S+ \S+) exit (\d+)", s)
        mt = re.findall(r"task \d+: saved (\d+)/(\d+) nodes, (\d+) not solved, (\d+) s", s)
        mm = re.search(r"peak memory \(cgroup\): (\d+)", s)
        if not (m0 and m1):
            rows.append(dict(file=os.path.basename(f), ok=False))
            continue
        fmt = "%Y-%m-%d %H:%M:%S"
        el = (datetime.strptime(m1.group(1), fmt) - datetime.strptime(m0.group(5), fmt)).total_seconds()
        rows.append(dict(file=os.path.basename(f), ok=True, task=int(m0.group(1)), job=m0.group(2), cpu=re.sub(r"\s+", " ", m0.group(4)), exit=int(m1.group(2)), elapsed=el,
                         saved=int(mt[-1][0]) if mt else None, nodes=int(mt[-1][1]) if mt else None, mem=int(mm.group(1)) if mm else None))
    return rows


def frac_by(vals, w, edges=None):
    out = []
    if edges is None:
        for v in np.unique(vals):
            m = vals == v
            out.append(dict(value=float(v), nodes=int(m.sum()), wall=int(w[m].sum()), frac=float(w[m].mean())))
    else:
        for a, b in zip(edges[:-1], edges[1:]):
            m = (vals >= a) & (vals < b)
            if m.any():
                out.append(dict(lo=float(a), hi=float(b), nodes=int(m.sum()), wall=int(w[m].sum()), frac=float(w[m].mean())))
    return out


def part_count(d):
    k, s, t, c, caps, nfile = read_nodes(d)
    w = s == 1
    full = s == 0
    alpha, lf = R.A_NODES[k[:, 1]], R.LF_NODES[k[:, 3]]
    tw = t[w]
    logs = read_logs(d)
    good = [x for x in logs if x["ok"]]
    cpus = {}
    for x in good:
        cpus.setdefault(x["cpu"], []).append(x["elapsed"])
    res = dict(folder=os.path.basename(os.path.normpath(d)), files=nfile, cap_s=caps, nodes=int(len(s)), unique_nodes=int(len(np.unique(k, axis=0))), table_nodes=int(len(R.all_nodes())),
               n_full=int(full.sum()), n_wall=int(w.sum()), n_error=int((s == 2).sum()), frac_wall=float(w.mean()),
               solve_core_h=float(c.sum() / 3600), solve_core_h_wall=float(c[w].sum() / 3600), median_secs_full=float(np.median(c[full])), p90_secs_full=float(np.quantile(c[full], 0.9)),
               tau_max=float(R.TAU_GRID[-1]), wall_tau_quantiles={q: float(np.quantile(tw, float(q))) for q in ("0.1", "0.25", "0.5", "0.75", "0.9")},
               wall_tau_lt_0p001=int((tw < 1e-3).sum()), wall_tau_ge_half=int((tw >= 0.5 * R.TAU_GRID[-1]).sum()), wall_tau_ge_0p1=int((tw >= 0.1).sum()),
               by_piece=frac_by(k[:, 0], w), by_alpha=frac_by(alpha, w, [0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.51]), by_log10f=frac_by(lf, w, [8, 10, 12, 14, 16, 18, 20.6]), by_M=frac_by(k[:, 4], w),
               alpha_range=[float(R.A_NODES[0]), float(R.A_NODES[-1])], log10f_range=[float(R.LF_NODES[0]), float(R.LF_NODES[-1])],
               logs=len(logs), logs_bad=[x["file"] for x in logs if not x["ok"]], exit_nonzero=int(sum(x["exit"] != 0 for x in good)), tasks=len({x["task"] for x in good}),
               alloc_core_h=float(sum(x["elapsed"] for x in good) * CPUS / 3600), elapsed_h=[float(min(x["elapsed"] for x in good) / 3600), float(max(x["elapsed"] for x in good) / 3600)],
               mem_gb=[float(min(x["mem"] for x in good if x["mem"]) / 1e9), float(max(x["mem"] for x in good if x["mem"]) / 1e9)],
               by_cpu=[dict(cpu=n, tasks=len(v), median_h=float(np.median(v) / 3600)) for n, v in sorted(cpus.items())], jobs=sorted({x["job"].split("_")[0] for x in good}))
    p = os.path.join(OUT, "e56.json")
    json.dump(res, open(p, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "count":
        part_count(sys.argv[2])
    else:
        print(__doc__)
