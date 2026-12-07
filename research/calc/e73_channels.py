"""E73: 9-5-5 の正味の率の、過程ごとの内わけ(2026-12-07、ユーザー「率の内わけを出す」)。

読むもの(git に入れない): 手元の写しに足した診断の印字(NL_RHS_TRACE と NL_LEVEL_TRACE=9,5,5)つきで流した実行の記録。
  out/work/wm_955_rate/trace/{s0,s2,s4,s5,vc} : E72 と同じ状態(9-5-5 を ln N = -120 に置く)。右辺の 1 回めの内わけ。
  out/work/wm_955_rate/trace2/s5             : 同じ s5 で、過程ごとに質量の格子の節の値も印字したもの。
出すもの: 過程ごとの寄与(/年)、E72 の測った率との一致、増やす側の過程の率の質量による坂(節のあいだの対数補間)。
節の率の値そのものは出力に入れない(0 かどうかと、2 つの節の対数の差だけ)。
出力は out/e73.json。実行: research/calc から `python3 e73_channels.py`。
"""
import json
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
NODE = "p0_a44_s13_f8_m1"
W = os.path.join("out", "work", "wm_955_rate")
GAIN, LOSS = "422_533^955^BH", "622_955^432^Inf"
ZERO_LN = math.log(1e-300)


def read(d):
    txt = open(os.path.join(HERE, d, "run.log"), errors="replace").read()
    h = re.search(r"level trace (\S+): t = (\S+)\s+a = (\S+)\s+M = (\S+)\s+ln X = (\S+)\s+per yr: SR (\S+)\s+scattering (\S+)\s+GW (\S+)\s+total (\S+)\s+channels (\d+)\s+skipped \(two at the floor\) (\d+)", txt)
    ch = [(k, float(v), b == "true", w) for k, v, b, w in re.findall(r"    lt (\S+)\s+(\S+) /yr\s+bh (\w+)\s+m_drag \S+\s+with (.*)", txt)]
    r = dict(dir=d, level=h.group(1), spin=float(h.group(3)), mass=float(h.group(4)), lnN=float(h.group(5)), SR=float(h.group(6)), scattering=float(h.group(7)), GW=float(h.group(8)),
             total=float(h.group(9)), channels=int(h.group(10)), skipped_two_at_floor=int(h.group(11)),
             top=[dict(key=k, per_yr=v, into_bh=b, partners=w.strip()) for k, v, b, w in ch[:12]])
    d0 = dict((k, v) for k, v, _, _ in ch)
    r["gain"] = d0.get(GAIN, 0.0)
    r["loss"] = d0.get(LOSS, 0.0)
    r["rest"] = r["scattering"] - r["gain"] - r["loss"]
    r["n_printed"] = len(ch)
    return r, txt


def main():
    e72 = json.load(open(os.path.join(OUT, "e72.json")))["runs"]
    res = dict(gain_key=GAIN, loss_key=LOSS, runs={})
    for nm in ("s0", "s2", "s4", "s5", "vc"):
        r, _ = read(os.path.join(W, "trace", nm, NODE))
        r["rate_measured_e72"] = e72[nm]["rate_first_per_yr"]
        r["before_end_yr"] = e72[nm].get("before_end_yr")
        res["runs"][nm] = r
        print(nm, "spin %.6f M %.4f  loss %.4f  gain %.4g  rest %.4f  total %.6g  (E72 %.6g)  SR %.2g GW %.2g  channels %d skipped %d" % (
            r["spin"], r["mass"], r["loss"], r["gain"], r["rest"], r["total"], r["rate_measured_e72"], r["SR"], r["GW"], r["channels"], r["skipped_two_at_floor"]))
    print("s5 top:", [(x["key"], round(x["per_yr"], 5), x["partners"]) for x in res["runs"]["s5"]["top"][:9]])

    # --- the mass grid of the channel rates (from the run with the node values printed)
    _, txt = read(os.path.join(W, "trace2", "s5", NODE))
    g = {}
    for k, jb, w, nodes, lnr in re.findall(r"    lt (\S+)\s+\S+ /yr.*\n\s+grid: bracket (\d+) w (\S+)\s+node masses \[(.*?)\]\s+ln\|rate\| at nodes \[(.*?)\]", txt):
        nd = [float(x) for x in nodes.split(",")]
        lr = [float(x) for x in lnr.split(",")]
        j = int(jb)
        g[k] = dict(bracket=j, w=float(w), node_masses=nd, zero_at_node=[x < ZERO_LN + 5.0 for x in lr], dln_rate_between_bracket_nodes=lr[j] - lr[j - 1])
    res["grid"] = {k: g[k] for k in (GAIN, LOSS)}
    gg = g[GAIN]
    nd = gg["node_masses"]
    dlnM = math.log(nd[1] / nd[0])
    res["grid_dlnM"] = dlnM
    res["gain_slope_dlnR_dlnM_pred"] = gg["dln_rate_between_bracket_nodes"] / dlnM
    res["gain_fraction_of_node_value_s5"] = math.exp(gg["dln_rate_between_bracket_nodes"] * gg["w"])
    res["gain_at_lower_node_per_yr_if_same_cloud"] = res["runs"]["s5"]["gain"] / res["gain_fraction_of_node_value_s5"]
    res["dM_per_efold"] = res["runs"]["s5"]["mass"] / abs(res["gain_slope_dlnR_dlnM_pred"])
    # measured slope of the gain between the states (same 4-2-2 and 5-3-3)
    R = res["runs"]
    res["gain_slope_measured"] = {a + "_" + b: math.log(R[b]["gain"] / R[a]["gain"]) / math.log(R[b]["mass"] / R[a]["mass"]) for a, b in (("s2", "s4"), ("s4", "s5"))}
    # alpha at the two nodes of the bracket and at the start of the node (alpha scales with M; 0.4177228808 at M = 300)
    a0 = 0.4177228808233067
    j = gg["bracket"]
    res["alpha"] = dict(start=a0, lower_node=a0 * nd[j - 1] / 300.0, upper_node=a0 * nd[j] / 300.0, s5=a0 * R["s5"]["mass"] / 300.0)
    # mass at which the interpolated gain equals the loss of s5 (same cloud): where the sign flips
    for k in ("grid", "grid_dlnM", "gain_slope_dlnR_dlnM_pred", "gain_fraction_of_node_value_s5", "gain_at_lower_node_per_yr_if_same_cloud", "dM_per_efold", "gain_slope_measured", "alpha"):
        print(k, res[k])
    json.dump(res, open(os.path.join(OUT, "e73.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
