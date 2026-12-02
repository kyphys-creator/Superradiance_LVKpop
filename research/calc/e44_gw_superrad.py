"""E44: 公開コード(Witte & Mummery)の Teukolsky の消滅の表を、SuperRad(Siemonsen, May, East、arXiv:2211.03845。PyPI の superrad 0.3.0)と比べる(2026-12-01)。

SuperRad は、Kerr 時空のスカラーの雲(m = 1 と 2、いちばん育つ準位 211・322)が出す重力波の出力を、Teukolsky の式の数値解から出して持っている。
出力は「飽和したスピン」(omega_R = m Omega_H)での値で、alpha の関数として返る(RelScalar.power_gw。雲の質量を 1、BH の質量を 1 にした値 P~)。
公開コードの表は消滅の率 Gamma(du/dtau = -2 Gamma u^2、u = N/(G M^2)、tau = mu t)なので、P~ = 2 Gamma (omega/mu) / (omega/mu)^2 = 2 Gamma mu/omega
(雲の質量を M_c = omega N と数える。M_c = mu N と数えると (omega/mu)^2 だけ変わる。両方を出す)。
表は、SuperRad の飽和のスピン(RelScalar._spinsat)に、スピンについて log の線形で内挿する。
  compare   211×211 と 322×322 を比べる(出力 out/e44.json)
SuperRad はユーザーの許可でダウンロードし、Refs/code/superrad_pkg に展開した(git に入れない。Python の環境には入れていない)。値はリポジトリに写さない(比だけ)。
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out")
CODE = os.path.abspath(os.path.join(HERE, "..", "..", "Refs", "code"))
sys.path.insert(0, os.path.join(CODE, "superrad_pkg"))
import e40_kerr_tables as E40  # noqa: E402


def table(level):
    """消滅の表 level×level の行: alpha, スピン, Gamma_kerr, 比, omega~(重力波の振動数 / mu。2 omega_R/mu)、印。"""
    T = E40.tables(E40.EXT)
    path = [p for k, p in T.items() if k[0] == "ann" and k[1] == level and k[2] == level][0]
    rows = []
    for ln in open(path):
        if ln.startswith("#") or not ln.strip():
            continue
        c = ln.split()
        rows.append((float(c[0]), float(c[1]), float(c[2]), float(c[4]), float(c[6]), c[13].split(":")[0]))
    return rows


def part_compare():
    from superrad.rel_sca_cloud import RelScalar
    S = RelScalar()
    out = {}
    for m, level in ((1, (2, 1, 1)), (2, (3, 2, 2))):
        rows = table(level)
        res = []
        for a in sorted({r[0] for r in rows}):
            try:
                asat = float(S._spinsat(m, a))
            except Exception:                                    # noqa: BLE001
                continue
            if not (0.0 < asat < 0.998):
                continue
            col = sorted([r for r in rows if r[0] == a and r[5] in ("ok", "broad")], key=lambda r: r[1])
            sp = np.array([r[1] for r in col])
            if len(col) < 2 or not (sp[0] <= asat <= sp[-1]):
                continue
            g = float(np.exp(np.interp(asat, sp, np.log([r[2] for r in col]))))
            w = float(np.interp(asat, sp, [r[4] for r in col]))                 # Re omega / mu(Leaver)
            j = int(np.searchsorted(sp, asat))
            p_sr = float(S.power_gw(m, a, asat))
            res.append(dict(alpha=a, a_sat=asat, omega_over_mu=w, ratio_wm_over_superrad=2 * g / w / p_sr, ratio_if_Mc_is_muN=2 * g * w / p_sr,
                            wm_spin_step_factor=float(col[j][2] / col[j - 1][2]) if 0 < j < len(col) else None,
                            wm_kerr_over_nr=float(np.exp(np.interp(asat, sp, np.log([r[3] for r in col])))), superrad_branch="fit" if a < (0.2 if m == 1 else 0.34) else "interp"))
        y = np.array([r["ratio_wm_over_superrad"] for r in res])
        out["%d%d%d" % level] = dict(n=len(res), alpha_min=res[0]["alpha"], alpha_max=res[-1]["alpha"], ratio_min=float(y.min()), ratio_max=float(y.max()), ratio_median=float(np.median(y)), rows=res)
        print("=== %d%d%d x itself: %d alpha points, WM / SuperRad min %.3f median %.3f max %.3f" % (level + (len(res), y.min(), np.median(y), y.max())))
        for r in res:
            print("  alpha %.4f a_sat %.4f | WM/SuperRad %.3f (M_c = mu N: %.3f) | WM Kerr/NR %.3g | neighbouring spins differ x%.2f | SuperRad %s" % (
                r["alpha"], r["a_sat"], r["ratio_wm_over_superrad"], r["ratio_if_Mc_is_muN"], r["wm_kerr_over_nr"], r["wm_spin_step_factor"] or float("nan"), r["superrad_branch"]))
    path = os.path.join(OUT, "e44.json")
    json.dump(dict(compare=out), open(path, "w"), indent=1, default=float)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "compare":
        part_compare()
    else:
        raise SystemExit(__doc__)
