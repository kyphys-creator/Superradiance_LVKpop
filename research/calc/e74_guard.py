"""E74: 率の係数の 1e20 の切り捨て。E73 の「306 の節で 0」の理由と、同じことが起きている過程の数(2026-12-07、ユーザー「同じ過程を数える」)。

読むもの(git に入れない):
  out/work/wm_955_rate/trace3/s5/.../run.log : 手元の写しに足した診断の印字(NL_SC_ZERO_REPORT=1)。過程ごとに、質量の格子の節で
        「1e20 の切り捨てにかかる」「0 か無い」の印を並べたもの(alpha=0.418、log10 f = 10.0、M = 300 の節)。
  out/work/wm_955_rate/trace2/s5/.../run.log : E73 の、節ごとの対数の値つきの印字(増やす側の過程が切り捨ての何倍かを出すのに使う)。
  out/work/wm_955_rate/s5                    : 雲にある準位(ln N > -60)を決める状態。
節の率の値そのものは出力に入れない(印と、切り捨てに対する比だけ)。
出力は out/e74.json。実行: research/calc から `python3 e74_guard.py`。
"""
import collections
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out")
from e58_avg_trial import read_wm  # noqa: E402

NODE = "p0_a44_s13_f8_m1"
W = os.path.join("out", "work", "wm_955_rate")
GAIN = "422_533^955^BH"
GUARD = 1.0e20


def main():
    txt = open(os.path.join(HERE, W, "trace3", "s5", NODE, "run.log"), errors="replace").read()
    h = re.search(r"sc zero report: (\d+) channels, (\d+) mass nodes \[(.*?)\]\s+initial M (\S+)", txt)
    s = re.search(r"sc zero report: dropped by the guard at some node (\d+)\s+zero or missing at some node (\d+)\s+off at every node (\d+)\s+off at some nodes only (\d+)", txt)
    nodes = [float(x) for x in h.group(3).split(",")]
    rows = re.findall(r"    zr (\S+)\s+guard (\d+)\s+zero (\d+)\s+max log10 of the kept (\S+)\s+at initial M log10 (\S+)\s+split (\w+)", txt)
    res = dict(channels=int(h.group(1)), node_masses=nodes, initial_mass=float(h.group(4)), guard_at_some_node=int(s.group(1)), zero_or_missing_at_some_node=int(s.group(2)),
               off_at_every_node=int(s.group(3)), off_at_some_nodes_only=int(s.group(4)), listed=len(rows))
    # populated levels of the cloud just before it starts to rearrange
    t, S, chi, M, modes = read_wm(os.path.join(HERE, W, "s5", NODE))
    L = np.log(np.maximum(S[:, 1], 1e-300))
    pop = {"".join(str(int(v)) for v in m[:3]): float(L[i]) for i, m in enumerate(modes) if L[i] > -60.0 and tuple(m[:3]) != (9, 5, 5) and max(m[:3]) < 10}
    res["populated"] = pop
    mass = float(M[1])
    j = max(k for k in range(len(nodes) - 1) if nodes[k] <= mass)      # bracket [nodes[j], nodes[j+1]]
    res["bracket_nodes"] = [nodes[j], nodes[j + 1]]
    c = collections.Counter()
    pat_g = collections.Counter()
    pump = []
    for k, g, z, mx, ini, sp in rows:
        pat_g[g + "/" + z] += 1
        a, rest = k.split("_", 1)
        cc = rest.split("^")
        if len(cc) != 3:
            c["other key form"] += 1
            continue
        b, f, x = cc
        gl, gu = g[j] == "1", g[j + 1] == "1"
        if not (gl or gu):
            continue
        c["guard_in_bracket"] += 1
        c["guard_one_node_only" if gl != gu else "guard_both_nodes"] += 1
        if gl != gu:
            c["one_node_only_upper" if gu else "one_node_only_lower"] += 1
        if a in pop and b in pop:
            c["both_initial_populated"] += 1
            if f not in pop:
                c["both_initial_populated_final_not"] += 1
            if gl != gu:
                c["both_initial_populated_one_node_only"] += 1
                pump.append(dict(key=k, guard=g, final_populated=f in pop))
        elif sum(1 for q in (a, b, f) if q in pop) >= 2:
            c["final_and_one_initial_populated"] += 1
    res["bracket_counts"] = dict(c)
    res["patterns_top"] = [dict(guard_zero=p, n=n) for p, n in pat_g.most_common(16)]
    res["ramp_channels_both_initial_populated"] = pump
    # the gain channel of E73
    g = [r for r in rows if r[0] == GAIN]
    res["gain"] = dict(key=GAIN, guard=g[0][1], zero=g[0][2], split_table=g[0][5] == "true")
    t2 = open(os.path.join(HERE, W, "trace2", "s5", NODE, "run.log"), errors="replace").read()
    m = re.search(r"    lt " + re.escape(GAIN) + r"\s+\S+ /yr.*\n\s+grid: bracket (\d+) w \S+\s+node masses \[.*?\]\s+ln\|rate\| at nodes \[(.*?)\]", t2)
    lr = [float(x) for x in m.group(2).split(",")]
    npow = 4      # two occupations besides the first: the stored log has + 4 ln(M_initial / M_node)
    ratio = [math.exp(v - npow * math.log(res["initial_mass"] / nodes[i])) / GUARD for i, v in enumerate(lr)]
    res["gain"]["ratio_to_guard_at_nodes"] = [r if r > 1e-100 else None for r in ratio]
    # ratio at the upper node from the two nodes below it (same slope in ln alpha)
    r7, r8 = ratio[j - 1], ratio[j]
    res["gain"]["ratio_to_guard_upper_node_extrapolated"] = r8 * (r8 / r7)
    res["f4_note"] = "coefficient ~ f^-4: a factor 100 per 0.5 in log10 f"
    print(json.dumps({k: v for k, v in res.items() if k not in ("ramp_channels_both_initial_populated",)}, ensure_ascii=False, indent=0)[:3500])
    print(len(pump), [p["key"] for p in pump][:40])
    json.dump(res, open(os.path.join(OUT, "e74.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
