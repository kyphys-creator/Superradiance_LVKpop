"""E63: つり合いの解法の正しさの確かめを、ほかの 7 節で(2026-12-06、ユーザー「ほかの節でも確かめる」)。

実行は out/work/wm_qss_spot3(E62 の 2 回目と同じ設定、1 節 2400 秒まで)。git に入れない。
各節の run.log を e62_spot.part_spot で読み、ニュートン法が収束した窓だけで比(つり合いの点の率 / 振動の平均の率)を集める。
窓ごとに、振動の大きさ(準位ごとの ln<N> − <ln N> のいちばん大きい値)と、窓の長さ / 不安定な固有値の周期も出す。
出力は out/e63.json。実行: research/calc から `python3 e63_spot7.py`。公開コードの値は写さない。
"""
import glob
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out")
from e62_spot import part_spot  # noqa: E402

D = os.path.join(OUT, "work", "wm_qss_spot3")
ALPHA_PER_EV_MSUN = 7.4847e9  # G Msun / (hbar c^3) in 1/eV
OSC_MIN = 1e-3  # 振動している窓とみなす下限(ln<N> − <ln N>)


def main(D=D, out="e63.json"):
    p = os.path.join(OUT, out)
    os.path.exists(p) and os.replace(p, p + ".bak")
    for d in sorted(x for x in glob.glob(os.path.join(D, "p*")) if os.path.isdir(x)):
        part_spot(os.path.relpath(os.path.join(d, "run.log"), HERE), os.path.basename(d), None, out)
    os.path.exists(p + ".bak") and os.remove(p + ".bak")
    res = json.load(open(p))
    tot = dict(windows=0, converged=0, osc=0, w1=0, w3=0, w7=0, over7=0)
    for name in sorted(k for k in res if k.startswith("p")):
        r = res[name]
        txt = open(r["log"], errors="replace").read()
        m = re.search(r"FullRel_fa_(\S+?)_ma_(\S+?)_MBH_(\S+?)_spin_(\S+?)_", txt)
        fa, ma, M, s0 = (float(x) for x in m.groups())
        r.update(alpha=ma * M * ALPHA_PER_EV_MSUN, log10f=math.log10(fa), M=M, spin0=s0, resumed="Resuming with overridden u0" in txt,
                 wall=("wall-clock limit at" in txt), n_no_balance=txt.count("qss: no balance point at"))
        r["handback"] = [dict(t_yr=float(t), reached_minus_t_yr=float(q) - float(t), first_step_yr=float(h), n_try=int(n)) for t, q, h, n in
                         re.findall(r"qss hand-back failed: retcode \w+ at t = (\S+)\s+reached (\S+)\s+first step (\S+)\s+try (\d+)", txt)]
        c = [x for x in r["checkpoints"] if x["converged"]]
        for x in c:
            x["win_over_period"] = x["window_yr"] * abs(x["eig_im"]) / (2 * math.pi) if x["eig_im"] else None
            x["oscillating"] = x["osc_size"] is not None and x["osc_size"] > OSC_MIN
        o = [x for x in c if x["oscillating"]]
        r["n_converged"], r["n_osc"] = len(c), len(o)
        if o:
            r["osc_dlna_min"], r["osc_dlna_max"] = min(x["dlna_ratio"] for x in o), max(x["dlna_ratio"] for x in o)
            r["osc_dlnM_min"], r["osc_dlnM_max"] = min(x["dlnM_ratio"] for x in o), max(x["dlnM_ratio"] for x in o)
        dev = [max(abs(x["dlna_ratio"] - 1), abs(x["dlnM_ratio"] - 1)) for x in o]
        r["dev"] = dev
        tot["windows"] += r["n_checkpoints"]; tot["converged"] += len(c); tot["osc"] += len(o)
        tot["w1"] += sum(v <= 0.0105 for v in dev); tot["w3"] += sum(0.0105 < v <= 0.03 for v in dev)
        tot["w7"] += sum(0.03 < v <= 0.07 for v in dev); tot["over7"] += sum(v > 0.07 for v in dev)
        print("\n== %s  alpha %.3f  log10f %.2f  M %g  resumed %s  %s  t_end %.4g of %.4g  int %.0f s  windows %d conv %d osc %d  stretches %d steps %d  kicks %d  jumps %d  nobal %d  handback_failed %d  final spin %s mass %s"
              % (name, r["alpha"], r["log10f"], M, r["resumed"], "WALL" if r["wall"] else r["retcode"], r["t_end_yr"], r["t_max_yr"], r["integration_s"], r["n_checkpoints"], len(c), len(o),
                 r["stretches"], r["qss_steps"], r["spot_kicks"], r["avg_jumps"], r["n_no_balance"], r["handback_failed"], r["final_spin"], r["final_mass"]))
        for x in c:
            print("   t %.4g  win %.3g yr (%.3g periods)  act %d  osc %.2e %s  a %.4f  M %.4f  eig %.3g %.3g" % (x["t_yr"], x["window_yr"], x["win_over_period"] or float("nan"), x["active"], x["osc_size"],
                                                                                                    "osc" if x["oscillating"] else "flat", x["dlna_ratio"], x["dlnM_ratio"], x["eig_re"] or float("nan"), x["eig_im"] or float("nan")))
    res["total"] = tot
    lines = open(os.path.join(D, "rss.log")).read().split("\n")
    res["rss_peak_GB"] = max(float(l.split()[-1]) for l in lines if "julia_rss_GB" in l)
    json.dump(res, open(p, "w"), indent=1, ensure_ascii=False)
    print("\ntotal", tot, "rss peak", res["rss_peak_GB"])


if __name__ == "__main__":
    a = sys.argv[1:]          # [実行のフォルダ(out/work の下の名前) 出力の json の名前]。なければ E63 の 7 節
    main(os.path.join(OUT, "work", a[0]), a[1]) if len(a) == 2 else main()
