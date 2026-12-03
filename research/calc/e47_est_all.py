"""E47: E39 の準位ごとの見積もりを、重力波の表をそろえた解(E45 の N8kerr_all)を背景にしてやり直す(l = m = 3 の列、5 点)。
見積もりそのものは  python3 e39_level_growth.py scan 5 2509,2744,19010750,19011191,19030901 N8kerr_all <Refs/code/gw_kerr_all_est>
  (gw_kerr_all_est = E45 の gw_kerr_all + 除いた列の準位の遷移の表 60 個(E40 で作った、gw_kerr_ext にだけある表))。
  collect : 3 通りの結果を集める。前の解(out/work/e39_N8kerr_zfix)、新しい解(out/work/e39_N8kerr_all)、60 表なしで流したもの(out/work/e39_N8kerr_all_missing60)
実行: research/calc から。出力: out/e47.json
"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
RUNS = {"zfix": "e39_N8kerr_zfix", "all": "e39_N8kerr_all", "all_missing60": "e39_N8kerr_all_missing60"}


def part_collect():
    code = os.path.join(HERE, "..", "..", "Refs", "code")
    ls = lambda d: {f for f in os.listdir(os.path.join(code, d)) if f.endswith(".dat")}   # noqa: E731
    extra = sorted(ls("gw_kerr_all_est") - ls("gw_kerr_all"))
    out = dict(tables=dict(all=len(ls("gw_kerr_all")), all_est=len(ls("gw_kerr_all_est")), extra=len(extra), extra_upper_levels=sorted({f.split("_")[1] for f in extra}),
                           extra_lower_levels=sorted({f.split("_")[2][:-4] for f in extra})), runs={})
    for nm, d in RUNS.items():
        rows = []
        for f in sorted(glob.glob(os.path.join(OUT, "work", d, "pid*.json"))):
            r = json.load(open(f))
            e = {x["level"]: x for x in r["excluded"]}
            inc = dict(r["ladders"]["3"]["included"])
            lad3 = sorted([x for x in r["excluded"] if x["l"] == x["m"] == 3], key=lambda x: x["margin"])
            rows.append(dict(pid=r["pid"], piece=r["piece"], alpha=r["alpha"], L_833=inc.get("833"), L_933=e["933"]["L_max"], margin_933=e["933"]["margin"],
                             closest_m3=lad3[0]["level"], margin_closest_m3=lad3[0]["margin"], grows=r["grows"], n_validated=len(r["validation"]),
                             max_abs_dL=max([v["max_abs_dL"] for v in r["validation"]] or [0.0]), kerr_dir=os.path.basename(r["kerr_dir"])))
        out["runs"][nm] = rows
        for x in rows:
            print("%-14s pid %-9d p%2d a %.3f | 833 L %6.1f | 933 L %6.1f margin %6.1f | closest m=3 %-8s %6.1f | grows %2d | check %6.1f | %s" % (
                nm, x["pid"], x["piece"], x["alpha"], x["L_833"], x["L_933"], x["margin_933"], x["closest_m3"], x["margin_closest_m3"], len(x["grows"]), x["max_abs_dL"], x["kerr_dir"]))
    json.dump(out, open(os.path.join(OUT, "e47.json"), "w"), indent=1, default=float)
    print(json.dumps(out["tables"]))


if __name__ == "__main__":
    {"collect": part_collect}[sys.argv[1]]()
