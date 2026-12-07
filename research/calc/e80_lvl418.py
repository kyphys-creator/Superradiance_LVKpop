"""E80: 「率が 0 か無い過程」の理由(率のファイルの alpha の上の端)と、alpha=0.418 の高いスピンの節で育つ準位
(2026-12-07、ユーザー「率が 0 の過程を調べる」「育つ準位を確かめる」)。

率のファイル(公開コードの rate_sve、git に入れない)からは、ファイルごとの alpha の端と点の数だけを数える。率の値は出力に入れない。
out/work/wm_noguard/full の実行の記録からは、E75 の節の「0 の印」の並びを数える。

読むもの(git に入れない): out/work/wm_lvl418/<節>(NL_RATE_GUARD=1e300、NL_AVG=1 NL_QSS=1 NL_T_REBASE=1、上限 600 秒)。
節: alpha=0.418 の log10 f = 8.75・10.0・11.5 と、比べる相手の alpha=0.319 の log10 f = 8.75(どれも M=1、p=1・js=20)。
出力は out/e80.json。実行: research/calc から `python3 e80_lvl418.py`。公開コードの値は写さない。
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out")
from e58_avg_trial import read_wm  # noqa: E402

W = os.path.join("out", "work", "wm_lvl418")
NODES = {"p1_a44_s20_f3_m0": (0.418, 8.75), "p1_a44_s20_f8_m0": (0.418, 10.0), "p1_a44_s20_f14_m0": (0.418, 11.5), "p1_a41_s20_f3_m0": (0.319, 8.75)}


RATE_DIR = os.path.join(HERE, "..", "..", "Refs", "code", "wm_n9", "src", "rate_sve")
UNIT = 0.3728


def lv(x):
    return tuple(int(v) for v in x.split("-")) if "-" in x else (int(x[0]), int(x[1]), int(x[2]))


def files():
    """率のファイル: alpha の上の端を 0.3728 の何倍かで分け、3 つの準位の m の最小と比べる。"""
    import collections
    amax, npts, amin, match, n = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter(), 0
    for f in os.listdir(RATE_DIR):
        if not f.endswith("_LvrHc_.dat"):
            continue
        rows = [ln.split() for ln in open(os.path.join(RATE_DIR, f)) if ln.strip()]
        a = [float(r[0]) for r in rows if float(r[1]) != 0.0]
        if not a:
            continue
        n += 1
        am = max(a)
        k = round(am / UNIT)
        on = abs(am / UNIT - k) < 0.03
        mmin = min(lv(x)[2] for x in f[: -len("_LvrHc_.dat")].split("_")[:3])
        amax["%dx" % k if on else "other"] += 1
        npts[len(a) if len(a) == 15 else "fewer"] += 1
        amin["0.03" if abs(min(a) - 0.03) < 1e-9 else "other"] += 1
        match["end = 0.3728 * m_min" if on and k == mmin else ("end = 0.3728 * k, k != m_min" if on else "other end")] += 1
        if am < max(float(r[0]) for r in rows):
            match["zero rows above the end"] += 1
    return dict(files=n, end_in_units_of_0p3728=dict(amax), points=dict(npts), first_alpha=dict(amin), end_vs_m_min=dict(match))


def zero_report():
    """E75 の節(alpha=0.418、M=300、切り捨てなし)の、質量の格子の節ごとの「0」の並び。"""
    import collections
    import re
    txt = open(os.path.join(HERE, "out", "work", "wm_noguard", "full", "p0_a44_s13_f8_m1", "run.log"), errors="replace").read()
    h = re.search(r"sc zero report: (\d+) channels, (\d+) mass nodes \[(.*?)\]\s+initial M (\S+)", txt)
    nodes = [float(x) for x in h.group(3).split(",")]
    rows = re.findall(r"    zr (\S+)\s+guard (\d+)\s+zero (\d+)\s+max log10 of the kept \S+\s+at initial M log10 \S+\s+split (\w+)", txt)
    pat = collections.Counter(z for _, _, z, _ in rows)
    alpha = [0.4177228808233067 * m / float(h.group(4)) for m in nodes]
    return dict(channels=int(h.group(1)), node_masses=nodes, node_alpha=alpha, listed=len(rows), patterns=dict(pat),
                high_mass_end_only=sum(1 for _, _, z, _ in rows if re.fullmatch(r"0+1+", z) is not None),
                split_true=sum(1 for r in rows if r[3] == "true"), zero_at_both_nodes_of_the_last_bracket=sum(1 for _, _, z, _ in rows if z[-2:] == "11"),
                final_leg=dict(collections.Counter(k.split("^")[-1] for k, _, _, _ in rows)))


def main():
    res = dict(rate_files=files(), zero_report=zero_report())
    print(json.dumps(res, ensure_ascii=False)[:1800])
    for tag, (al, lf) in NODES.items():
        t, S, chi, M, modes = read_wm(os.path.join(HERE, W, tag))
        L = np.log(np.maximum(S, 1e-300)).T      # (times, levels)
        mx = L.max(axis=0)
        order = np.argsort(-mx)[:6]
        top = [dict(level="-".join(str(int(v)) for v in modes[i][:3]), m=int(modes[i][2]), lnN_max=float(mx[i]), t_at_max=float(t[int(np.argmax(L[:, i]))]),
                    lnN_end=float(L[-1, i])) for i in order]
        # the m of the level that holds the largest occupation at each time, and the time when half of the spin drop is done
        dchi = chi[0] - chi
        half = float(t[int(np.argmax(dchi >= 0.5 * dchi[-1]))]) if dchi[-1] > 0 else None
        i_half = int(np.argmax(dchi >= 0.5 * dchi[-1])) if dchi[-1] > 0 else 0
        lead = int(np.argmax(L[i_half]))
        m1 = [i for i, q in enumerate(modes) if int(q[2]) == 1]
        res.setdefault("nodes", {})[tag] = dict(alpha=al, log10f=lf, chi0=float(chi[0]), chi_end=float(chi[-1]), drop=float(chi[0] - chi[-1]), M0=float(M[0]), M_end=float(M[-1]),
                        mass_loss_frac=float(1 - M[-1] / M[0]), t_end=float(t[-1]), t_half_drop=half,
                        leading_level_at_half_drop="-".join(str(int(v)) for v in modes[lead][:3]), top=top,
                        m1_lnN_max=float(mx[m1].max()), m1_best="-".join(str(int(v)) for v in modes[m1[int(np.argmax(mx[m1]))]][:3]),
                        non_m1_lnN_max=float(np.delete(mx, m1).max()))
        r = res["nodes"][tag]
        print(tag, "alpha %.3f lf %.2f  chi %.4f -> %.4f (drop %.4f)  mass loss %.4f  half drop at %.3g yr, leading %s" % (
            al, lf, r["chi0"], r["chi_end"], r["drop"], r["mass_loss_frac"], half or 0, r["leading_level_at_half_drop"]))
        for q in top:
            print("    %-8s lnN max %.2f at %.3g yr, end %.2f" % (q["level"], q["lnN_max"], q["t_at_max"], q["lnN_end"]))
    json.dump(res, open(os.path.join(OUT, "e80.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
