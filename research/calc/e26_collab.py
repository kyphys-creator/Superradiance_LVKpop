"""E26: 共同研究者の集団解析(O3+O4a の 142 個の BBH、2026-11-27)が使った chi_SR の版で、その解析の図の設定を見直す。

共同研究者が使えるのはコミットして push した share/chi_sr(いまの版は E21 の版。三準位 211・322・544 の運動論の表)だけなので、
それをそのまま読む(どの時点の版を取ったかは確かめていない。E18 以降、印 0・1・2 の点の値は同じ)。数値は共同研究者の結果ではなく、この版の chi_SR の性質である。
  alpha  : alpha = 0.30(固定点の表の上端。これより上の固定点は印 3 で chi0 を返す)と 0.5 に当たる質量。
  regime : 解析の図の設定(chi0 = 0.7・0.9、mu = 0.75e-12・1.95e-12 eV、年齢 1 Myr・47 Myr・2.2 Gyr、log10 f = 9--20.5)で、
           3--100 M_sun の質量のどこが印 0--5 になるか(つながった質量の区間で)。印 3 は予言ではなく chi0 を返す所。
  largef : f が大きい極限: log10 f = 15、17.5 の値と、表の上端 log10 f = 20.5 の値の差。
  ages   : 年齢の事前分布(1 Myr--2.2 Gyr の対数一様)の中央値と、E22 の年齢との比。準平衡ではスピンは f^2 T でしか
           入らないので、年齢の比の平方根が f の比になる。
  bayes  : 共同研究者の ln B(引用した値)から、自己相互作用と自由場のベイズ因子と、f の事前分布の体積の罰(オッカムの因子)。
           尤度が log10 f > 15 の領域 R で自由場と同じなら B_SI/FF = pi(R) / P_post(R)(pi は事前、P_post は事後の確率)。
           事前は log10 f の一様で、上端 20、下端は P_prior(log10 f < 15) = 0.55 から読む。
以下は査読(2026-11-28)で加えた確かめ。
  envelope: 共同研究者の自由場の表(図の黒の破線)は、生まれたスピン chi0 によらない曲線である。この版の chi_SR で
           「chi0 をいろいろ変えたときの、年齢 T のあとのスピンの最大値」(包絡)を自由場の極限(log10 f = 20.5)で出し、
           chi0 = 0.7 の値と並べる。破線を図から読んだ値(目測)も入れておく。
  spindown: f = 1e12--1e13 GeV で、3--100 M_sun のどれだけが回転を失うか(chi0 = 0.7、mu = 0.75e-12 eV、年齢 47 Myr・2.2 Gyr・6 Gyr)。
  crit   : m = 1、2 の臨界スピンと、それが 0.7 になる alpha と質量。印 3 の範囲(固定点で alpha > 0.30)で chi0 = 0.7 の BH の
           本当の値がありうる範囲は [m = 2 の臨界スピン, 0.7]。
  figread: 図の読み方の本文で引いた点の値と印(図と同じ設定で、この版の chi_SR から)。
出力: out/e26.json
"""
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SHARE = os.path.join(HERE, "..", "..", "share", "chi_sr")
sys.path.insert(0, SHARE)
import chi_sr  # noqa: E402

MUS = (0.75e-12, 1.95e-12)
CHI0S = (0.7, 0.9)
TS = (1e6, 4.7e7, 2.2e9)
LFS = (9.0, 12.0, 12.5, 13.0, 15.0, 17.5, 20.5)
MGRID = np.geomspace(3.0, 100.0, 1200)


def segments(M, reg):
    """印ごとの、つながった質量の区間 [[M_lo, M_hi], ...](格子の点で)。"""
    out = {}
    start = 0
    for i in range(1, len(M) + 1):
        if i == len(M) or reg[i] != reg[start]:
            out.setdefault(int(reg[start]), []).append([round(float(M[start]), 2), round(float(M[i - 1]), 2)])
            start = i
    return out


def main():
    rev = subprocess.run(["git", "log", "-1", "--format=%h %ad", "--date=short", "--", "chi_sr.py", "chi_sr_tables.npz"],
                         cwd=SHARE, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=SHARE, capture_output=True, text=True).stdout.strip()
    model = chi_sr.ChiSR(os.path.join(SHARE, "chi_sr_tables.npz"))
    res = {"chi_sr_commit": rev, "chi_sr_uncommitted_changes": dirty or "none",
           "ALPHA_MAX": float(model.ALPHA_MAX), "ALPHAS_top": float(model.ALPHAS[-1])}

    # alpha と質量
    al = {}
    for mu in MUS:
        a1 = float(model.alpha(np.array([1.0]), np.array([mu]))[0])          # alpha / (M / M_sun)
        al[f"{mu:.2e}"] = {"alpha_per_Msun": a1, "M_at_alpha_0.30": 0.30 / a1, "M_at_alpha_0.5": 0.5 / a1}
    res["alpha"] = al

    # 印の地図
    reg_out = {}
    for mu in MUS:
        for c0 in CHI0S:
            for T in TS:
                for lf in LFS:
                    chi, reg = model(MGRID, c0, T, mu, 10 ** lf)
                    key = f"mu{mu:.2e}_chi0{c0}_T{T:.1e}_lf{lf}"
                    reg_out[key] = {"segments": segments(MGRID, reg),
                                    "frac": {int(r): round(float(np.mean(reg == r)), 3) for r in np.unique(reg)},
                                    "chi_min": round(float(chi.min()), 3), "M_at_chi_min": round(float(MGRID[np.argmin(chi)]), 2)}
    res["regime"] = reg_out

    # f が大きい極限
    lg = {}
    for mu in MUS:
        for T in TS:
            top, rtop = model(MGRID, 0.7, T, mu, 10 ** 20.5)
            row = {}
            for lf in (15.0, 17.5):
                v, r = model(MGRID, 0.7, T, mu, 10 ** lf)
                d = np.abs(v - top)
                row[f"lf{lf}"] = {"max_abs_diff": round(float(d.max()), 4), "M_at_max": round(float(MGRID[np.argmax(d)]), 2),
                                  "M_with_diff_gt_0.02": segments(MGRID, (d > 0.02).astype(int)).get(1, [])}
            row["regime_at_lf20.5"] = segments(MGRID, rtop)
            lg[f"mu{mu:.2e}_T{T:.1e}"] = row
    res["largef"] = lg

    # 年齢
    med = float(np.sqrt(1e6 * 2.2e9))
    res["ages"] = {"loguniform_1Myr_2.2Gyr_median_yr": med,
                   "f_ratio_E22_first_gen_default_1.5Gyr_vs_median": float(np.sqrt(1.5e9 / med)),
                   "f_ratio_6Gyr_vs_median": float(np.sqrt(6e9 / med)),
                   "f_ratio_6Gyr_vs_2.2Gyr": float(np.sqrt(6e9 / 2.2e9))}

    # ベイズ因子(共同研究者の解析ノートの値を引用: ln B はボソンなしに対して)
    lnB = {"free": (6.61, 0.33), "si": (5.95, 0.32), "si_sig001": (1.88, 0.33), "free_2peak": (10.03, 0.34)}
    p_prior_lt15, p_post_lt15, top = 0.55, 0.05, 20.0
    lo = (15 - p_prior_lt15 * top) / (1 - p_prior_lt15)                 # 一様な事前の下端
    res["bayes"] = {"quoted_lnB_vs_noboson": lnB,
                    "lnB_si_vs_free": round(lnB["si"][0] - lnB["free"][0], 3),
                    "err_si_vs_free": round(float(np.hypot(lnB["si"][1], lnB["free"][1])), 3),
                    "lnB_sig001_vs_free": round(lnB["si_sig001"][0] - lnB["free"][0], 3),
                    "lnB_sig001_vs_si": round(lnB["si_sig001"][0] - lnB["si"][0], 3),
                    "lnB_2peak_vs_free": round(lnB["free_2peak"][0] - lnB["free"][0], 3),
                    "profile_lf12.5_dlnL_old_prior_young": [-4.5, -6.8, -8.0],          # 解析ノートの図から読んだ値
                    "profile_lf12.5_L_ratio_prior": float(np.exp(-6.8)),
                    "odds_free_vs_noboson": float(np.exp(lnB["free"][0])),
                    "prior_lower_edge_from_0.55": round(lo, 3),
                    "P_lt15_if_lower_edge_9": round(6 / 11, 4),
                    "occam_crude_ln_pi_R_edge9": round(float(np.log(5 / 11)), 3),
                    "occam_ln_pi_R_over_post_R_edge9": round(float(np.log((5 / 11) / (1 - p_post_lt15))), 3),
                    "occam_crude_if_lower_edge": {str(e): round(float(np.log((top - 15) / (top - e))), 3) for e in (5, 9, 12)}}

    # --- 以下は査読で加えた確かめ ---
    # 包絡: chi0 を変えたときの「年齢 T のあとのスピン」の最大値(自由場の極限)
    c0g = np.linspace(0.01, 0.99, 197)
    env_out = {}
    for mu, T, Ms in ((0.75e-12, 4.7e7, (3, 3.25, 3.5, 4, 4.5, 5, 10, 15, 20, 21, 22, 23, 24, 25, 27, 30, 40, 60, 73)),
                      (1.95e-12, 4.7e7, (3, 5, 6, 7, 7.5, 8, 8.5, 9, 10, 15, 20, 28)),
                      (0.75e-12, 2e6, (3, 4, 4.25, 4.5, 5, 6, 20, 25, 28, 30, 33, 40))):
        Ms = np.array(Ms, float)
        c, r = model(Ms[:, None], c0g[None, :], T, mu, 10 ** 20.5)
        j = np.argmax(c, axis=1)
        v, rv = model(Ms, 0.7, T, mu, 10 ** 20.5)
        call, rall = model(MGRID[:, None], c0g[None, :], T, mu, 10 ** 20.5)
        e_all = call.max(axis=1)
        v_all, _ = model(MGRID, 0.7, T, mu, 10 ** 20.5)
        sel = e_all < 0.7                                    # chi0 = 0.7 が包絡より上で生まれる所だけで比べる
        d = np.where(sel, e_all - v_all, 0.0)
        env_out[f"mu{mu:.2e}_T{T:.1e}"] = {
            "points": {f"{M:g}": {"envelope": round(float(c[i, j[i]]), 3), "chi0_of_max": round(float(c0g[j[i]]), 2),
                                  "flag_of_max": int(r[i, j[i]]), "chi0_0.7": round(float(v[i]), 3), "flag_0.7": int(rv[i])}
                       for i, M in enumerate(Ms)},
            "M_where_env_minus_chi07_gt_0.05": segments(MGRID, (d > 0.05).astype(int)).get(1, []),
            "max_env_minus_chi07": round(float(d.max()), 3), "M_at_max": round(float(MGRID[np.argmax(d)]), 2),
            "max_diff_10_to_20": round(float(d[(MGRID >= 10) & (MGRID <= 20)].max()), 3),
            "max_diff_30_to_60": round(float(d[(MGRID >= 30) & (MGRID <= 60)].max()), 3)}
    env_out["dashed_read_from_figure_by_eye"] = {
        "mu7.50e-13_T4.7e+07": {"3": 0.5, "20": 0.42, "25": 0.30}, "mu7.50e-13_T2.0e+06": {"4": 1.0, "28": 0.55, "33": 0.37},
        "mu1.95e-12_T4.7e+07": {"7": 0.41, "9": 0.27, "28": 0.70}}
    res["envelope"] = env_out

    # 小さい f で、どれだけの質量の範囲が回転を失うか
    sd = {}
    for T in (4.7e7, 2.2e9, 6e9):
        for lf in (12.0, 12.5, 13.0):
            c, r = model(MGRID, 0.7, T, 0.75e-12, 10 ** lf)
            lo6 = MGRID[c < 0.6]
            sd[f"T{T:.1e}_lf{lf}"] = {"chi_min": round(float(c.min()), 3), "M_at_min": round(float(MGRID[np.argmin(c)]), 1),
                                     "frac_lt_0.6": round(float(np.mean(c < 0.6)), 3), "frac_lt_0.5": round(float(np.mean(c < 0.5)), 3),
                                     "M_range_lt_0.6": [round(float(lo6.min()), 1), round(float(lo6.max()), 1)] if len(lo6) else None,
                                     "chi_min_30_to_53.4": round(float(c[(MGRID >= 30) & (MGRID < 53.4)].min()), 3)}
    res["spindown"] = sd

    # 臨界スピン
    ag = np.linspace(0.05, 0.6, 5501)
    c1g, c2g = model.chic(ag, 1), model.chic(ag, 2)
    a1_07, a2_07 = float(np.interp(0.7, c1g, ag)), float(np.interp(0.7, c2g, ag))
    res["crit"] = {"alpha_chic1_eq_0.7": round(a1_07, 4), "alpha_chic2_eq_0.7": round(a2_07, 4),
                   "M_chic1_eq_0.7": {k: round(a1_07 / v["alpha_per_Msun"], 1) for k, v in al.items()},
                   "M_chic2_eq_0.7": {k: round(a2_07 / v["alpha_per_Msun"], 1) for k, v in al.items()},
                   "chic": {f"{a:g}": [round(float(model.chic(np.array([a]), 1)[0]), 3), round(float(model.chic(np.array([a]), 2)[0]), 3)]
                            for a in (0.204, 0.30, 0.35, 0.40)},
                   "max_error_of_flag3_for_chi0_0.7": round(0.7 - float(model.chic(np.array([0.30]), 2)[0]), 3),
                   "chic1_at_30Msun_mu0.75e-12": round(float(model.chic(model.alpha(np.array([30.0]), np.array([0.75e-12])), 1)[0]), 3),
                   "chic1_at_3Msun_mu0.75e-12": round(float(model.chic(model.alpha(np.array([3.0]), np.array([0.75e-12])), 1)[0]), 3)}

    # 図の読み方の本文で引いた点
    def pts(Ms, T, mu, lf):
        c, r = model(np.array(Ms, float), 0.7, T, mu, 10 ** lf)
        return {f"{M:g}": [round(float(x), 3), int(k)] for M, x, k in zip(Ms, c, r)}
    fr = {"spin47_mu1.95_lf15": pts((8, 13, 17, 20.5, 21), 4.7e7, 1.95e-12, 15),
          "spin47_mu1.95_lf12.5": pts((3, 8, 14, 14.5, 20, 21), 4.7e7, 1.95e-12, 12.5),
          "spin47_mu1.95_lf17.5": pts((6, 6.3, 6.5, 7), 4.7e7, 1.95e-12, 17.5),
          "fsweep_mu1.95_lf11.4": pts((5, 10, 12, 14, 20), 4.7e7, 1.95e-12, 11.4),
          "fsweep_mu1.95_lf15.6": pts((8, 9.5, 13, 20.5, 21), 4.7e7, 1.95e-12, 15.6),
          "fsweep_mu1.95_lf17.0": pts((20.5, 20.7, 24, 25, 28, 29), 4.7e7, 1.95e-12, 17.0),
          "fsweep_mu1.95_lf17.5": pts((20.7, 22, 23, 28, 29), 4.7e7, 1.95e-12, 17.5),
          "fsweep_mu1.95_lf19.5": pts((7, 7.5, 8, 9), 4.7e7, 1.95e-12, 19.5),
          "fsweep_mu0.75_lf12.3": pts((13, 20, 25, 30, 36, 37), 4.7e7, 0.75e-12, 12.3),
          "fsweep_mu0.75_lf19.8": pts((3, 21.5, 22, 30, 73, 74), 4.7e7, 0.75e-12, 19.8),
          "age_2Myr_lf15": pts((4, 4.5, 5.5, 35, 37, 45, 53, 54), 2e6, 0.75e-12, 15),
          "age_219Myr_lf15": pts((20, 30, 38, 53, 54), 2.19e8, 0.75e-12, 15),
          "musweep_mb1.20_lf12": pts((13, 17, 22, 23), 4.7e7, 1.20e-12, 12),
          "musweep_mb2.09_lf12": pts((7, 9, 13, 14), 4.7e7, 2.09e-12, 12)}
    for T in (2e6, 2.19e8):
        c, r = model(MGRID, 0.7, T, 0.75e-12, 1e15)
        fr[f"flags_age_T{T:.2e}_lf15"] = segments(MGRID, r)
    res["figread"] = fr

    # ベイズ因子の追加: sigma_SR を固定した実行で同じ見積もり、図 prof の曲線のずれの期待値
    p_post_lt15_fixed = 0.24
    med_old, med_young = float(np.sqrt(3e8 * 2.2e9)), float(np.sqrt(1e6 * 1e7))
    res["bayes"].update({
        "occam_sigfixed_ln_pi_R_over_post_R": round(float(np.log((5 / 11) / (1 - p_post_lt15_fixed))), 3),
        "lnB_free_sigfixed_estimate": round(lnB["si_sig001"][0] - float(np.log((5 / 11) / (1 - p_post_lt15_fixed))), 2),
        "profile_expected_shift_dex": {"old_vs_prior": round(0.5 * float(np.log10(med_old / med)), 2),
                                       "prior_vs_young": round(0.5 * float(np.log10(med / med_young)), 2),
                                       "E22_1.5Gyr_vs_old": round(0.5 * float(np.log10(1.5e9 / med_old)), 2),
                                       "6Gyr_vs_old": round(0.5 * float(np.log10(6e9 / med_old)), 2)},
        "median_old_yr": med_old, "median_young_yr": med_young})

    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    with open(os.path.join(HERE, "out", "e26.json"), "w") as fo:
        json.dump(res, fo, indent=1)
    print(json.dumps({k: res[k] for k in ("chi_sr_commit", "chi_sr_uncommitted_changes", "ALPHA_MAX", "ALPHAS_top", "alpha", "ages", "bayes")},
                     indent=1))
    for k in ("envelope", "spindown", "crit", "figread"):
        print(k, json.dumps(res[k], ensure_ascii=False))
    for k, v in res["largef"].items():
        print(k, json.dumps(v))
    for k, v in res["regime"].items():
        if "chi00.7" in k and ("T4.7e+07" in k):
            print(k, v["frac"], {r: s for r, s in v["segments"].items() if r in (3, 4, 5)}, "chi_min", v["chi_min"], "@", v["M_at_chi_min"])


if __name__ == "__main__":
    main()
