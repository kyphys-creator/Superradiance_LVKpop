"""E29: 新しい値の表(単体版 share/chi_sr8)と、先行研究の結果の整合の確かめ(2026-11-29、ユーザー指示)。

比べる量は、どれもこのノートの模型(単体版の表、多倍長の率、8 準位の解)で計算する。文献の値は、原文で確かめた値
(Refs/notes/ の抜き書き。式・表・節の番号つき)を使い、図から読んだ値はそう書く。

  A. 超放射の率: 211 の最大の成長率(Dolan 0705.2880 の Table I の 6 点)。
  B. 自由場での排除範囲(表の f の上端): 事象のスピンから排除されるボソンの質量の範囲。
     GW241011(LVK 2510.26931、T = 1e5 yr で [0.3, 2.6]e-12 eV)、GW231123・GW190517(Aswathi+ 2507.20979、T = 1e5 yr で
     [0.55, 3.3]e-13・[2.2, 11]e-13 eV)。どれも SuperRad の「年齢 T のあとに持ちうる最大のスピン」と、主星のスピンの比べ。
  C. 集団の論文の写像(Ning+ 2607.01317 の式 (5)・(6): N_efolds = 180 で順に飽和): 同じ写像をこのノートの率で作り、表の自由場の
     値と比べる。QCD アクシオンの f での自己相互作用の効き(同論文: 最終スピンは最大で約 0.05 変わる)。
  D. 自己相互作用の準平衡での回転の失い方(BGLS 2011.11646 の式 (60) の kappa の形と、そこから出る閉じた式)。
  E. 準平衡に入る f の境(BGLS の式 (54)・(56)・(59)、Table II)。
  F. X 線連星からの f の下限(Witte & Mummery 2412.03655。図から読んだ値): GRS 1915+105、Cyg X-1(控えめ)、M33 X-7、LMC X-1。
  G. GW231123 からの f の下限(Caputo+ 2507.21788 の要旨: f >~ 1e14 GeV)と、GW190517 の帯(Aswathi+ の App. D、図から読んだ値)。
  I. 自己相互作用の率: 主要項の係数(BGLS Table V・VI)と、211x211->322xBH の相対論的な補正(Witte & Mummery の Fig. 3、a~ = 0.95。
     図から読んだ値、E7)。D の比を、このノートの率を入れた二準位の準平衡の式で説明できるかも見る。
  H. 二準位(211・322)で足りる alpha の範囲(BGLS: alpha <~ 0.2、Witte & Mummery: alpha <~ 0.15)。8 準位の解(out/e24_runs)から。
出力: out/e29.json
実行: cd research && ~/miniforge3/bin/python3 calc/e29_literature.py
"""
import glob
import json
import os
import sys
import warnings

import numpy as np
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "share", "chi_sr8"))
warnings.simplefilter("ignore")
import relcorr  # noqa: E402
import sr  # noqa: E402
from chi_sr8 import ChiSR8  # noqa: E402

MODEL = ChiSR8(os.path.join(HERE, "..", "..", "share", "chi_sr8", "chi_sr8_tables.npz"))
F_FREE = 10.0 ** 20.5
MPL = 1.220890e19                     # BGLS の M_pl = 1/sqrt(G) [GeV]
KSR, KBH, KINF = 1.0 / 24.0, 4.3e-7, 1.1e-8   # BGLS Table I・V・VI
CHI_TOP = 0.995


def rp(a):
    return 1.0 + np.sqrt(1.0 - a ** 2)


# ---------- A. 率 ----------
def part_rates():
    rows = []
    for a, am, lit in ((0.7, 0.187, 3.33e-10), (0.8, 0.231, 2.16e-9), (0.9, 0.293, 1.55e-8), (0.95, 0.343, 4.88e-8), (0.98, 0.393, 1.11e-7), (0.99, 0.421, 1.50e-7)):
        ours = am * sr.gamma_mp_over_mu(am, a, 2, 1, 1)                    # M Im(omega)
        ana = am * sr.gamma_over_mu(am, a, 2, 1, 1)
        rows.append(dict(a=a, M_mu=am, dolan=lit, ours=float(ours), ratio=float(ours / lit), analytic_over_dolan=float(ana / lit)))
    return rows


# ---------- B. 自由場での排除範囲 ----------
def chi_max(M, mu, T, f=F_FREE):
    """年齢 T のあとに持ちうる最大のスピン(初期スピンについての最大)。有効でない点は上の端。"""
    c0 = np.concatenate([np.linspace(0.05, 0.95, 37), [0.97, 0.98, 0.99, CHI_TOP]])
    lo, hi, r = MODEL.bounds(M, c0[:, None], T, mu[None, :], f)
    return hi.max(axis=0), (r == 3).any(axis=0)


def part_free_exclusion():
    out = []
    cases = [("GW241011 primary", 19.6, (17.1, 23.2), 0.69, 1e5, (0.3e-12, 2.6e-12), "LVK 2510.26931, text and superrad_macros.tex"),
             ("GW241011 primary", 19.6, (17.1, 23.2), 0.69, 1e7, (0.19e-12, 4.0e-12), "LVK 2510.26931, Fig. 11 top (read off)"),
             ("GW231123 primary", 137.0, (120.0, 159.0), 0.71, 1e5, (0.55e-13, 3.3e-13), "Aswathi+ 2507.20979, Sec. Constraints"),
             ("GW190517 primary", 39.2, (30.0, 53.1), 0.60, 1e5, (2.2e-13, 11e-13), "Aswathi+ 2507.20979, Sec. Constraints")]
    for name, M, Mr, clow, T, lit, src in cases:
        row = dict(event=name, M=M, chi_lower90=clow, T_yr=T, literature_eV=list(lit), source=src)
        for tag, Mv in (("M_median", M), ("M_low", Mr[0]), ("M_high", Mr[1])):
            mu = np.geomspace(0.02e-12, 0.5 / MODEL.alpha(Mv, 1.0), 600)       # alpha <= 0.5(表の上端)
            cm, has3 = chi_max(Mv, mu, T)
            ex = cm < clow
            if ex.any():
                i = np.flatnonzero(ex)
                runs = np.split(i, np.flatnonzero(np.diff(i) > 1) + 1)
                row[tag] = dict(excluded_eV=[float(mu[i[0]]), float(mu[i[-1]])], alpha=[float(MODEL.alpha(Mv, mu[i[0]])), float(MODEL.alpha(Mv, mu[i[-1]]))],
                                intervals_eV=[[float(mu[q[0]]), float(mu[q[-1]])] for q in runs if len(q) >= 3],
                                gaps=[dict(mu_eV=[float(mu[a[-1] + 1]), float(mu[b[0] - 1])], alpha=[float(MODEL.alpha(Mv, mu[a[-1] + 1])), float(MODEL.alpha(Mv, mu[b[0] - 1]))],
                                           chi_max=[float(cm[a[-1] + 1:b[0]].min()), float(cm[a[-1] + 1:b[0]].max())], no_value=int(has3[a[-1] + 1:b[0]].sum()), n=int(b[0] - a[-1] - 1))
                                      for a, b in zip(runs[:-1], runs[1:])],
                                gaps_inside=int(np.sum(~ex[i[0]:i[-1] + 1])), upper_edge_is_table_limit=bool(i[-1] == len(mu) - 1),
                                no_value_points=int(has3[i[0]:i[-1] + 1].sum()))
            else:
                row[tag] = None
        out.append(row)
    return out


# ---------- C. Ning+ の写像 ----------
LEVS = ((1, (2, 1, 1)), (2, (3, 2, 2)), (3, (4, 3, 3)), (4, (5, 4, 4)))


def nsw_map(M, chi0, mu, T, nef=180.0):
    """Ning+ の式 (5)・(6) の形: m = 1, 2, ... の順に、年齢のうちに nef 回の e-fold を育てられる準位が、率 x 年齢 = nef に
    なるスピンまで回転を落とす。率は、このノートの多倍長の率(占有数の率)。"""
    a = float(MODEL.alpha(M, mu))
    chi = chi0
    k = (mu / sr.HBAR_EVS) * T * sr.YR
    for m, lev in LEVS:
        g = lambda c: sr.gamma_mp_over_mu(a, c, *lev, sr.NORM_N) * k - nef   # noqa: E731
        if g(chi) > 0:
            lo = 1e-4
            if g(lo) > 0:
                chi = lo
            else:
                chi = brentq(g, lo, chi, xtol=1e-10)
    return chi


def part_nsw():
    res = {}
    Ms = np.geomspace(5.0, 66.0, 60)                       # alpha <= 0.5 は mu = 0.75e-12 で 66.8 Msun まで
    for mu in (0.75e-12, 0.3e-12):
        for T in (1e8, 6e9):
            for c0 in (0.7, 0.9):
                tab, r = MODEL(Ms, c0, T, mu, F_FREE)
                ref = np.array([nsw_map(float(M), c0, mu, T) for M in Ms])
                ok = np.isin(r, (0, 1, 5))
                d = np.abs(tab - ref)[ok]
                j = int(np.argmax(np.abs(tab - ref) * ok))
                res["mu%.2e|T%.0e|chi0%.1f" % (mu, T, c0)] = dict(n=int(ok.sum()), max_abs_diff=float(d.max()), median_abs_diff=float(np.median(d)),
                                                               share_above_0_03=float((d > 0.03).mean()), at_M=float(Ms[j]), table=float(tab[j]), mapping=float(ref[j]),
                                                               curve=[[round(float(M), 2), round(float(x), 4), round(float(y), 4), int(q)] for M, x, y, q in zip(Ms, tab, ref, r)])
    # QCD アクシオンの f での自己相互作用の効き(m_a = 0.57 neV (1e16 GeV / f_a))
    rng = np.random.default_rng(29)
    n = 200000
    mu = np.exp(rng.uniform(np.log(1e-13), np.log(5e-12), n))
    M = rng.uniform(5.0, 100.0, n)
    c0 = rng.uniform(0.0, 0.99, n)
    T = np.exp(rng.uniform(np.log(1e7), np.log(1.4e10), n))
    fq = 1e16 * 0.57e-9 / mu
    cq, rq = MODEL(M, c0, T, mu, fq)
    cf, rf = MODEL(M, c0, T, mu, F_FREE)
    ok = np.isin(rq, (0, 1)) & np.isin(rf, (0, 1))
    d = np.abs(cq - cf)[ok]
    res["qcd_axion_vs_free"] = dict(n=int(ok.sum()), max_abs_diff=float(d.max()), q99=float(np.quantile(d, 0.99)), q999=float(np.quantile(d, 0.999)),
                                    share_above_0_05=float((d > 0.05).mean()), share_above_0_01=float((d > 0.01).mean()),
                                    f_qcd_range_GeV=[float(fq.min()), float(fq.max())])
    return res


# ---------- D. BGLS の準平衡での回転の失い方 ----------
def t_cross(M, c0, mu, f, target, tmax_tau=0.129):
    """表で、スピンが target を下回る年齢 [yr](対数で補間)。届かなければ None。印 3 の年齢は使わない。"""
    T = np.geomspace(1e-2, tmax_tau / mu, 1600)
    c, r = MODEL(M, c0, T, mu, f)
    ok = r != 3
    i = np.flatnonzero(ok & (c < target))
    if len(i) == 0:
        return None
    i = int(i[0])
    if i == 0 or not ok[i - 1]:
        return None
    return float(np.exp(np.interp(target, [c[i], c[i - 1]], [np.log(T[i]), np.log(T[i - 1])])))


def bgls_time(alpha, mu, f, ai, af):
    """BGLS の式 (36)・(55a) から出る閉じた式(Refs/notes/theory_rates.md 4.5): x = a - 2 alpha r+ で dx/dt = -K x^{3/2}。"""
    r = rp(ai)
    K = (2 / np.sqrt(3)) * KSR ** 1.5 * np.sqrt(KINF) * alpha ** 5 * (mu / sr.HBAR_EVS) * (f / MPL) ** 2 / (KBH * r)
    xi, xf = ai - 2 * alpha * r, af - 2 * alpha * r
    return (2 / K) * (xf ** -0.5 - xi ** -0.5) / sr.YR


_CORR = None
K_OURS = None


def _corr():
    global _CORR, K_OURS
    if _CORR is None:
        _CORR = relcorr.Corr(relcorr.load())
        pr = json.load(open(os.path.join(HERE, "out", "kinn_procs.json")))
        K_OURS = (pr["211x211->322"]["kappa"], pr["322x322->211"]["kappa"])
    return _CORR


def two_level_time(alpha, mu, f, ai, af):
    """二準位の準平衡の式(BGLS (36)・(55a) の形)に、このノートの率を入れたもの: 超放射は多倍長の率、自己相互作用は
    hyd.py の係数に相対論的な補正。da/dt = -Gamma_SR eps_eq、eps_eq = (2/sqrt 3) sqrt(gamma_inf Gamma_SR) / gamma_BH。"""
    C = _corr()
    iB, iI = C.names.index("211x211->322"), C.names.index("322x322->211")
    a = np.linspace(af, ai, 400)
    s4 = (MPL / f) ** 4
    inv = np.empty(len(a))
    for k, x in enumerate(a):
        ci, ch = C(alpha, float(x))
        gsr = sr.gamma_mp_over_mu(alpha, float(x), 2, 1, 1, sr.NORM_N)
        gbh = K_OURS[0] * alpha ** 11 * rp(x) * s4 * (ci[iB] + ch[iB])
        ginf = K_OURS[1] * alpha ** 8 * s4 * (ci[iI] + ch[iI])
        inv[k] = (np.sqrt(3) / 2) * gbh / (np.sqrt(ginf) * gsr ** 1.5)
    return float(np.trapz(inv, a) / (mu / sr.HBAR_EVS) / sr.YR)


def part_rates_si():
    C = _corr()
    iB = C.names.index("211x211->322")
    rows = []
    for a, wm in zip((0.03, 0.05, 0.075, 0.10, 0.125, 0.15, 0.175, 0.20, 0.25, 0.30, 0.35), (1.0, 1.3, 1.7, 2.5, 3.5, 4.4, 5.2, 5.2, 3.5, 2.2, 1.4)):
        ci, ch = C(a, 0.95)
        rows.append(dict(alpha=a, ours=float(ci[iB] + ch[iB]), wm_fig3_read_off=wm, ratio=float((ci[iB] + ch[iB]) / wm)))
    # 無限遠への放出 322x322 -> 211 の補正。E7 で同じ図(左)から読んだのは「alpha <= 0.2 で 0.9--1.2」だけ
    iI = C.names.index("322x322->211")
    rows_inf = []
    for a in (0.03, 0.05, 0.075, 0.10, 0.125, 0.15, 0.175, 0.20):
        ci, ch = C(a, 0.95)
        rows_inf.append(dict(alpha=a, ours=float(ci[iI] + ch[iI])))
    return dict(kappa_211x211_322BH=dict(ours=K_OURS[0], bgls_table_V=KBH, ratio=K_OURS[0] / KBH), kappa_322x322_211inf=dict(ours=K_OURS[1], bgls_table_VI=KINF, ratio=K_OURS[1] / KINF),
                correction_211x211_322BH_chi0p95=rows, correction_322x322_211inf_chi0p95=dict(wm_fig3_read_off_range=[0.9, 1.2], ours=rows_inf))


def split_factors(alpha, a):
    """準平衡で回転を失う時間の「このノートの率 / BGLS の主要項の率」を、スピン a の一点で三つの因子に分ける:
    超放射の率(時間は率の -3/2 乗)、211x211->322xBH の率(時間に比例)、322x322->211xinf の率(時間は率の -1/2 乗)。"""
    C = _corr()
    iB, iI = C.names.index("211x211->322"), C.names.index("322x322->211")
    ci, ch = C(alpha, a)
    g_lead = KSR * alpha ** 8 * (a - 2 * alpha * rp(a))
    g_ours = float(sr.gamma_mp_over_mu(alpha, a, 2, 1, 1, sr.NORM_N))
    f_sr = (g_lead / g_ours) ** 1.5
    f_bh = (K_OURS[0] / KBH) * float(ci[iB] + ch[iB])
    f_inf = ((K_OURS[1] / KINF) * float(ci[iI] + ch[iI])) ** -0.5
    return dict(spin=a, sr_rate_ours_over_leading=float(g_ours / g_lead), factor_sr=float(f_sr), factor_bh=float(f_bh), factor_inf=float(f_inf), product=float(f_sr * f_bh * f_inf))


def part_bgls():
    rows = []
    M = 10.0
    for alpha in (0.015, 0.02, 0.03, 0.04, 0.05, 0.07, 0.10, 0.13):
        mu = alpha / float(MODEL.alpha(M, 1.0))
        for ai, af in ((0.9, 0.8), (0.7, 0.6)):
            for lf in (13.0, 14.0, 15.0):
                tb = bgls_time(alpha, mu, 10.0 ** lf, ai, af)
                tt = t_cross(M, ai, mu, 10.0 ** lf, af)
                fbc = 2e16 * (ai / 0.9) ** 0.25 * min((alpha / 0.04) ** 0.75, (alpha / 0.04) ** 1.5)
                t2 = two_level_time(alpha, mu, 10.0 ** lf, ai, af)
                rows.append(dict(alpha=alpha, mu=mu, a_i=ai, a_f=af, log10_f=lf, f_over_fBC=float(10.0 ** lf / fbc), t_bgls_yr=float(tb), t_table_yr=tt,
                                 ratio=None if tt is None else float(tt / tb), t_two_level_our_rates_yr=t2, our_rates_over_bgls=float(t2 / tb),
                                 table_over_two_level_our_rates=None if tt is None else float(tt / t2), split_at_mid_spin=split_factors(alpha, 0.5 * (ai + af))))
    return rows


# ---------- E. 準平衡に入る f の境 ----------
def part_boundary():
    rows = []
    M = 10.0
    for alpha, ai, af in ((0.04, 0.9, 0.5), (0.07, 0.9, 0.6), (0.10, 0.9, 0.7)):
        mu = alpha / float(MODEL.alpha(M, 1.0))
        lfs = np.arange(12.0, 20.51, 0.25)
        ts = np.array([t_cross(M, ai, mu, 10.0 ** lf, af) or np.nan for lf in lfs])
        tfree = ts[-1]
        r = rp(ai)
        g = sr.gamma_mp_over_mu(alpha, ai, 2, 1, 1, sr.NORM_N)
        # BGLS (54)・(56) の kappa の形(eps_max = a_i - 2 alpha r+ を 211 が取りうる最大の占有数に使う)
        emax = ai - 2 * alpha * r
        L = np.log(sr.N0 * M ** 2)
        fth = MPL * (alpha ** 3 / (2 * L) * KBH * r * emax ** 2 / (KSR * ai)) ** 0.25
        feq = MPL * (np.sqrt(3) / 2 * alpha ** 3 * KBH * r * emax / np.sqrt(KSR * KINF * (ai - 2 * alpha * r))) ** 0.5
        ok = np.isfinite(ts)
        k = np.flatnonzero(ok & (ts > 2 * tfree))
        fx = float(lfs[k[-1]]) if len(k) else None           # これより上の f では、時刻が自由場の 2 倍以内
        # 同じ定義での BGLS の予言: 閉じた式の時刻(f^-2 に比例)が、表の自由場の時刻と同じになる f
        t1 = bgls_time(alpha, mu, 1e15, ai, af)
        f_same = float(1e15 * np.sqrt(t1 / tfree)) if np.isfinite(tfree) else None
        # 表の時刻を f について補間して、ちょうど自由場の 2 倍になる f
        fx2 = None
        if np.isfinite(tfree):
            kk = np.flatnonzero(ok)
            lt = np.log10(ts[kk] / tfree)
            j = np.flatnonzero((lt[:-1] > np.log10(2)) & (lt[1:] <= np.log10(2)))
            if len(j):
                j = int(j[-1])
                fx2 = float(10 ** np.interp(np.log10(2), [lt[j + 1], lt[j]], [lfs[kk][j + 1], lfs[kk][j]]))
        rows.append(dict(alpha=alpha, a_i=ai, a_f=af, t_free_yr=float(tfree), log10_f_where_time_is_twice_free=fx, f_where_table_time_is_twice_free=fx2,
                         bgls_closed_form_f_where_time_equals_free=f_same, bgls_f_thresh=float(fth), bgls_f_eq=float(feq),
                         bgls_f_BC=float(min(fth, feq)), bgls_table2_f_BC=float(2e16 * (ai / 0.9) ** 0.25 * min((alpha / 0.04) ** 0.75, (alpha / 0.04) ** 1.5)),
                         times=[[float(a), None if not np.isfinite(b) else float(b)] for a, b in zip(lfs, ts)], sr_rate_over_mu=float(g)))
    return rows


# ---------- F・G. f の下限 ----------
def f_min(M, c0, T, mu, target):
    """表で、年齢 T のあとのスピンが target を下回る最小の f [GeV]。値は上の端(印 3 は、有効な最後の年齢の値)。"""
    lfs = np.arange(9.0, 20.51, 0.02)
    lo, hi, r = MODEL.bounds(M, c0, T, mu, 10.0 ** lfs)
    ex = hi < target
    if not ex.any():
        return None, None
    i = int(np.flatnonzero(ex)[0])
    if i == 0:
        return float(10.0 ** lfs[0]), int(r[0])
    lf = np.interp(target, [hi[i], hi[i - 1]], [lfs[i], lfs[i - 1]])
    return float(10.0 ** lf), int(r[i - 1])


def part_limits():
    out = {}
    xrb = [("GRS 1915+105", 12.4, 0.95, 4.5e7, {"WM Fig. 16 right, n<=5": {6: 1.9e12, 7: 1.5e12, 8: 1.3e12, 9: 0.96e12}, "WM Fig. 14, n<=3": {6: 3.0e12, 7: 2.2e12, 8: 1.7e12, 9: 1.5e12},
                                                 "WM Fig. 1": {6: 2.7e12, 7: 2.3e12, 8: 1.9e12, 9: 1.6e12, 10: 1.3e12}}),
           ("Cyg X-1 (conservative spin)", 21.2, 0.85, 4.8e6, {"WM Fig. 14, n<=3": {6: 1.1e13, 7: 8.3e12, 8: 6.7e12, 9: 6.4e12}}),
           ("M33 X-7", 15.65, 0.74, 2e6, {"WM Fig. 14, n<=3": {6: 2.8e13, 7: 2.0e13, 8: 1.8e13, 9: 1.4e13}}),
           ("LMC X-1", 10.91, 0.74, 5e6, {"WM Fig. 14, n<=3": {6: 3.8e13, 7: 2.7e13, 8: 1.9e13, 9: 1.5e13}})]
    rows = []
    for name, M, target, T, lit in xrb:
        for m13 in (6, 7, 8, 9, 10):
            mu = m13 * 1e-13
            fm, reg = f_min(M, CHI_TOP, T, mu, target)
            fm9, _ = f_min(M, 0.9, T, mu, target) if target < 0.9 else (None, None)
            tb = None
            a = float(MODEL.alpha(M, mu))
            # BGLS の閉じた式で、同じ条件(0.995 から target まで T で落ちる)になる f
            r = rp(CHI_TOP)
            K1 = (2 / np.sqrt(3)) * KSR ** 1.5 * np.sqrt(KINF) * a ** 5 * (mu / sr.HBAR_EVS) / (KBH * r) / MPL ** 2
            xi, xf = CHI_TOP - 2 * a * r, target - 2 * a * r
            fb = float(np.sqrt(2 * (xf ** -0.5 - xi ** -0.5) / (K1 * T * sr.YR)))
            rows.append(dict(object=name, M=M, alpha=a, T_yr=T, target_spin=target, mu_eV=mu, ours_f_min=fm, regime_just_below=reg, ours_f_min_chi0_0p9=fm9, bgls_closed_form_f=fb,
                             literature={k: v.get(m13) for k, v in lit.items()}, ratio_to_literature={k: (None if v.get(m13) is None or fm is None else float(fm / v[m13])) for k, v in lit.items()}))
    out["xray_binaries"] = rows
    # GW231123(CFW): M1 = 137、スピンの 90% の下端 0.71、tau_max = 1e5・1e6・1e7 yr
    g = []
    for T in (1e5, 1e6, 1e7):
        mus = np.geomspace(0.5e-13, 3.6e-13, 40)
        fr = [f_min(137.0, CHI_TOP, T, float(mu), 0.71) for mu in mus]
        fs = [x[0] for x in fr]
        regs = [x[1] for x in fr]
        arr = np.array([np.nan if x is None else x for x in fs])
        k = int(np.nanargmin(arr))
        g.append(dict(T_yr=T, lowest_f_min=float(arr[k]), at_mu_eV=float(mus[k]), alpha_there=float(MODEL.alpha(137.0, mus[k])), mu_range_with_limit=[float(mus[np.isfinite(arr)].min()), float(mus[np.isfinite(arr)].max())],
                      curve=[[float(a), None if not np.isfinite(b) else float(b)] for a, b in zip(mus, arr)], regimes=regs,
                      alphas=[float(MODEL.alpha(137.0, float(mu))) for mu in mus]))
    # 印 1(補間できる)の点だけでの値: 90% 区間の軽い側の質量 120 Msun と中央値 137 Msun、T = 1e5 yr
    g1 = []
    for M in (120.0, 137.0):
        for mu in (0.8e-13, 0.9e-13, 1.0e-13, 1.1e-13, 1.2e-13, 1.3e-13):
            fm, reg = f_min(M, CHI_TOP, 1e5, mu, 0.71)
            g1.append(dict(M=M, mu_eV=mu, alpha=float(MODEL.alpha(M, mu)), ours_f_min=fm, regime_just_below=reg))
    out["gw231123"] = dict(literature="Caputo+ 2507.21788 abstract: mu ~ [0.6, 5]e-13 eV, f >~ 1e14 GeV (lowest f near 1.3e-13 eV; figure read-off)", ours=g, points_with_regime=g1)
    # GW190517(Aswathi+ App. D: m = 1 だけ、BGLS の tau_sd、alpha <= 0.2、T = 1e5 yr。図から: 帯は 2.1--5.0e-13 eV、最小の f は 4.5e-13 eV の近くで約 2.5e14 GeV)
    h = []
    for mu in (2.5e-13, 3.5e-13, 4.5e-13, 5.0e-13):
        fm, reg = f_min(39.2, CHI_TOP, 1e5, mu, 0.60)
        h.append(dict(mu_eV=mu, alpha=float(MODEL.alpha(39.2, mu)), ours_f_min=fm, regime_just_below=reg))
    out["gw190517"] = dict(literature="Aswathi+ 2507.20979 Fig. 2 left (read off): band 2.1-5.0e-13 eV, lowest f ~2.5e14 GeV near 4.5e-13 eV, ~4e14 GeV at the upper edge", ours=h)
    return out


# ---------- F2. Witte & Mummery の手続きをまねた 95% の限界 ----------
def part_wm_emulation(n=200000, seed=2412):
    """WM の Sec. III の手続きを、この表でまねる(質量は 1 sigma の正規分布、初期スピンは 0--0.998 の一様、log f は 9--18 の一様、
    年齢は表の値。尤度は、下限型(GRS 1915+105)は「今のスピンが下限より下なら 0」、測定型は 2 sigma の幅から作った非対称の正規分布)。
    事後分布の log f の 95% 点を「排除される最小の f」とする。表の上端より上の初期スピン(0.995--0.998)は 0.995 として引く。
    有効でない点(印 3)は上の端を使う。"""
    rng = np.random.default_rng(seed)
    objs = [("GRS 1915+105", (12.4, 1.0, 2.0), ("limit", 0.95), 4.5e7, {6: 2.7e12, 7: 2.3e12, 8: 1.9e12, 9: 1.6e12, 10: 1.3e12}, "WM Fig. 1"),
            ("Cyg X-1 (conservative spin)", (21.2, 2.2, 2.2), ("meas", 0.92, 0.035, 0.025), 4.8e6, {6: 1.1e13, 7: 8.3e12, 8: 6.7e12, 9: 6.4e12}, "WM Fig. 14, n<=3"),
            ("M33 X-7", (15.65, 1.45, 1.45), ("meas", 0.84, 0.05, 0.05), 2e6, {6: 2.8e13, 7: 2.0e13, 8: 1.8e13, 9: 1.4e13}, "WM Fig. 14, n<=3"),
            ("LMC X-1", (10.91, 1.4, 1.4), ("meas", 0.92, 0.09, 0.03), 5e6, {6: 3.8e13, 7: 2.7e13, 8: 1.9e13, 9: 1.5e13}, "WM Fig. 14, n<=3")]
    rows = []
    for name, (Mc, sl, su), like, T, lit, src in objs:
        z = rng.standard_normal(n)
        M = np.maximum(Mc + np.where(z < 0, sl, su) * z, 1.5)
        a0 = rng.uniform(0.0, 0.998, n)
        lf = rng.uniform(9.0, 18.0, n)
        for m13, v in lit.items():
            mu = m13 * 1e-13
            lo, hi, r = MODEL.bounds(M, np.minimum(a0, CHI_TOP), T, mu, 10.0 ** lf)
            if like[0] == "limit":
                w = (hi >= like[1]).astype(float)
            else:
                d = hi - like[1]
                w = np.exp(-0.5 * (d / np.where(d < 0, like[2], like[3])) ** 2)
            k = np.argsort(lf)
            cw = np.cumsum(w[k]) / w.sum()
            q95 = float(10.0 ** lf[k][np.searchsorted(cw, 0.95)])
            rows.append(dict(object=name, mu_eV=mu, emulated_95pct_f=q95, literature_f=v, source=src, ratio=float(q95 / v), effective_samples=float(w.sum() ** 2 / (w ** 2).sum()),
                             share_no_value=float(np.average(r == 3, weights=np.maximum(w, 1e-300)))))
    return rows


# ---------- H. 二準位で足りる alpha ----------
def part_two_level():
    names = ["211", "322", "411", "422", "433", "511", "533", "544"]
    by = {}
    for fn in sorted(glob.glob(os.path.join(HERE, "out", "e24_runs", "run_1_*.npz"))):
        z = np.load(fn)
        y = z["y"]
        n = np.exp(y[:8] - y[:8].max())                       # 占有数(最大で割った。全体の比だけを使う)
        tot = np.exp(y[:8]).sum(axis=0)
        frac = np.exp(y[:8]) / tot
        chi = y[9] / y[8] ** 2
        cs = z["cs"]
        if float(z["f"]) > 1.0001e15 or float(z["chi0"]) <= cs[0]:
            continue                                          # 自己相互作用が効く f で、211 から育つ解だけ
        big = (tot > 1e-6 * tot.max()) & (chi > cs[1] + 0.02)  # 雲があり、スピンがまだ 322 の臨界より上にある時刻(二準位の段階)
        a = round(float(z["alpha0"]), 3)
        d = by.setdefault(a, dict(runs=0, max_frac={k: 0.0 for k in names[2:]}))
        d["runs"] += 1
        for i, k in enumerate(names):
            if i >= 2 and big.any():
                d["max_frac"][k] = max(d["max_frac"][k], float(frac[i][big].max()))
    rows = []
    for a in sorted(by):
        mf = by[a]["max_frac"]
        top = max(mf, key=mf.get)
        rows.append(dict(alpha=a, runs=by[a]["runs"], largest_outside_level=top, largest_outside_fraction=mf[top], fractions={k: round(v, 6) for k, v in mf.items()}))
    return rows


def main():
    res = {}
    res["A_rates"] = part_rates()
    print("A", json.dumps(res["A_rates"]), flush=True)
    res["B_free_exclusion"] = part_free_exclusion()
    print("B", json.dumps(res["B_free_exclusion"]), flush=True)
    res["D_bgls_spin_down"] = part_bgls()
    print("D", json.dumps([[r["alpha"], r["a_i"], r["log10_f"], r["ratio"], r["our_rates_over_bgls"], r["table_over_two_level_our_rates"]] for r in res["D_bgls_spin_down"]]), flush=True)
    res["I_si_rates"] = part_rates_si()
    print("I", json.dumps(res["I_si_rates"]), flush=True)
    res["E_boundary"] = part_boundary()
    print("E", json.dumps([{k: v for k, v in r.items() if k != "times"} for r in res["E_boundary"]]), flush=True)
    res["FG_limits"] = part_limits()
    print("F", json.dumps([[r["object"], r["mu_eV"], r["ours_f_min"], r["regime_just_below"], r["bgls_closed_form_f"], r["ratio_to_literature"]] for r in res["FG_limits"]["xray_binaries"]]), flush=True)
    print("G", json.dumps([{k: v for k, v in r.items() if k != "curve"} for r in res["FG_limits"]["gw231123"]["ours"]]), json.dumps(res["FG_limits"]["gw190517"]["ours"]), flush=True)
    res["F2_wm_emulation"] = part_wm_emulation()
    print("F2", json.dumps([[r["object"], r["mu_eV"], r["emulated_95pct_f"], r["literature_f"], round(r["ratio"], 2), round(r["effective_samples"]), round(r["share_no_value"], 3)] for r in res["F2_wm_emulation"]]), flush=True)
    res["H_two_level"] = part_two_level()
    print("H", json.dumps([[r["alpha"], r["largest_outside_level"], r["largest_outside_fraction"]] for r in res["H_two_level"]]), flush=True)
    res["C_ning_mapping"] = part_nsw()
    print("C", json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "curve"} for k, v in res["C_ning_mapping"].items()}), flush=True)
    with open(os.path.join(HERE, "out", "e29.json"), "w") as fo:
        json.dump(res, fo, indent=1)


if __name__ == "__main__":
    main()
