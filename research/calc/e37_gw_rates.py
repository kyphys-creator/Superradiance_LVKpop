"""E37: 公開コード(Witte & Mummery の Axion_SR)の、平らな時空の重力波の率を、独立な計算で確かめる(2026-11-30、ユーザー
「重力波の率をどちらにするかは計算の検証が可能な方法の方が望ましい」)。

公開コードの平らな時空の式(--gw_model nonrel)は、(a) 二つの準位のあいだの遷移を多重極の放射の式で、(b) 準位の対の消滅を平らな時空の
放射の式の主要項で、どちらも水素型の波動関数から計算する。ここでは、このノートの側で、公開コードとは別の作り方で同じ量を計算して比べる。

遷移(part tr): 非相対論的な場 Psi = sum_a sqrt(N_a) psi_a exp(-i (omega_a - mu) t) の、質量密度 rho = mu |Psi|^2 と質量の流れ
  j = Im(Psi^* grad Psi) の、準位 a・b の交差項(振動数 Omega = omega_a - omega_b)が出す重力波。Thorne (1980) の多重極の式
    P = G/(32 pi) sum_{l,m} < |d^{l+1} I^{lm}/dt^{l+1}|^2 + |d^{l+1} S^{lm}/dt^{l+1}|^2 >
    I^{lm} = 16 pi/(2l+1)!! sqrt((l+1)(l+2)/(2(l-1)l)) int rho r^l Y_lm^* d^3x
    S^{lm} = 32 pi/(2l+1)!! sqrt((l+2)/(2(l-1))) int r^l j . Y^{B,lm *} d^3x      (Y^B = L Y_lm / sqrt(l(l+1))、L = -i x cross grad)
  から、占有 u = N/(G M^2)、tau = mu t、delta = Omega/mu で
    du_a/dtau = - K alpha^(2-2L) delta^(2L+1) u_a u_b(質量)、 - K alpha^(4-2L) delta^(2L+1) u_a u_b(流れ)
  の係数 K を出す(長さは Bohr 半径 1/(mu alpha) の単位)。積分は、動径を Gauss-Laguerre、角度を Gauss-Legendre と等間隔の phi の
  数値積分で行う(Clebsch-Gordan 係数や閉じた式を使わない。公開コードは閉じた式)。
  多重極の式の規格化は、L = 2 について、教科書の直交座標の式(質量の四重極 P = G/5 <Q'''_ij Q'''_ij>、流れの四重極
  P = 16 G/45 <J'''_ij J'''_ij>)を同じ源に当てて確かめる(part norm)。

公開コードの値は、e37_gw_wm.jl が公開コードの関数を呼んで out/work/e37_gw_wm.txt に書き出す(git に入れない)。リポジトリに残すのは、
このノートの値と、公開コードの値との比だけ(out/e37.json)。

  python3 e37_gw_rates.py norm        多重極の式の規格化の確かめ(公開コードを使わない)
  python3 e37_gw_rates.py dump        公開コードの係数を書き出す(julia)
  python3 e37_gw_rates.py tr          遷移の係数を比べる
  python3 e37_gw_rates.py ann [並列]   消滅の率(平らな時空の式、有限の alpha)を比べる
"""
import json
import math
import os
import subprocess
import sys

import numpy as np
from scipy.special import genlaguerre, sph_harm_y

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
WMTXT = os.path.join(OUT, "work", "e37_gw_wm.txt")
# 比べる準位: このノートの 12 準位と、N_max = 8 で育つのを見た準位(E33)
LEVELS = [(2, 1, 1), (3, 1, 1), (3, 2, 2), (4, 1, 1), (4, 2, 2), (4, 3, 3), (5, 1, 1), (5, 2, 2), (5, 3, 3), (5, 4, 4), (7, 6, 6), (9, 8, 8),
          (8, 4, 4), (8, 6, 6), (8, 7, 7), (7, 3, 3), (6, 5, 5)]
ALPHAS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
NR, NTH, NPH = 140, 64, 48


def dfact(n):
    return 1.0 if n <= 0 else float(np.prod(np.arange(n, 0, -2, dtype=float)))


def radial(n, l, r):
    """水素型の動径の関数 R_nl(r)(Bohr 半径の単位、int R^2 r^2 dr = 1)と、その導関数。"""
    c = 2.0 / n ** 2 * math.sqrt(math.factorial(n - l - 1) / math.factorial(n + l))
    x = 2.0 * r / n
    Lg = genlaguerre(n - l - 1, 2 * l + 1)
    dLg = Lg.deriv()
    R = c * x ** l * np.exp(-r / n) * Lg(x)
    with np.errstate(divide="ignore", invalid="ignore"):
        dR = c * np.exp(-r / n) * ((l * x ** (l - 1) * (2.0 / n) if l > 0 else 0.0) * Lg(x) - x ** l / n * Lg(x) + x ** l * dLg(x) * (2.0 / n))
    return R, dR


def grids(na, nb):
    """動径(Gauss-Laguerre、重みの指数は exp(-(1/na + 1/nb) r))と角度の格子。"""
    beta = 1.0 / na + 1.0 / nb
    xr, wr = np.polynomial.laguerre.laggauss(NR)
    r = xr / beta
    w_r = wr * np.exp(xr) / beta                      # int_0^inf f(r) dr = sum w_r f(r)
    ct, wt = np.polynomial.legendre.leggauss(NTH)
    th = np.arccos(ct)
    ph = np.arange(NPH) * 2 * np.pi / NPH
    wp = np.full(NPH, 2 * np.pi / NPH)
    return r, w_r, th, wt, ph, wp


def ylm(l, m, th, ph):
    """Y_lm と d Y_lm / d theta(角度の格子の上、形は (theta, phi))。"""
    T, P = np.meshgrid(th, ph, indexing="ij")
    Y = sph_harm_y(l, m, T, P)
    Yp = sph_harm_y(l, m + 1, T, P) if abs(m + 1) <= l else np.zeros_like(Y)
    with np.errstate(divide="ignore", invalid="ignore"):
        dY = m / np.tan(T) * Y + math.sqrt((l - m) * (l + m + 1)) * np.exp(-1j * P) * Yp
    return Y, dY, T, P


def cross_source(sa, sb):
    """準位 a・b の交差項の源(exp(-i Omega t) の係数、N_a N_b = 1、mu = 1、Bohr 単位): 密度 rho_ab = psi_a psi_b^* と、
    流れ j_ab = (psi_b^* grad psi_a - psi_a grad psi_b^*) / (2 i) の球座標の成分。格子と重みも返す。"""
    (na, la, ma), (nb, lb, mb) = sa, sb
    r, w_r, th, wt, ph, wp = grids(na, nb)
    Ra, dRa = radial(na, la, r)
    Rb, dRb = radial(nb, lb, r)
    Ya, dYa, T, P = ylm(la, ma, th, ph)
    Yb, dYb, _, _ = ylm(lb, mb, th, ph)
    sinT = np.sin(T)
    rr = r[:, None, None]
    psa, psb = Ra[:, None, None] * Ya[None], Rb[:, None, None] * Yb[None]
    ga = (dRa[:, None, None] * Ya[None], Ra[:, None, None] * dYa[None] / rr, Ra[:, None, None] * (1j * ma * Ya / sinT)[None] / rr)      # (r, theta, phi) 成分
    gb = (dRb[:, None, None] * Yb[None], Rb[:, None, None] * dYb[None] / rr, Rb[:, None, None] * (1j * mb * Yb / sinT)[None] / rr)
    rho = psa * np.conj(psb)
    j = tuple((np.conj(psb) * ga[k] - psa * np.conj(gb[k])) / 2j for k in range(3))
    W = (w_r * r ** 2)[:, None, None] * wt[None, :, None] * wp[None, None, :]                 # d^3x の重み
    return dict(r=rr, T=T, P=P, rho=rho, j=j, W=W, th=th, ph=ph)


def moments(src, L, M):
    """質量の多重極 q = int rho r^L Y_LM^* と、流れの多重極 mm = int r^L j . Y^{B,LM *}。"""
    Y, dY, T, P = ylm(L, M, src["th"], src["ph"])
    q = np.sum(src["W"] * src["rho"] * src["r"] ** L * np.conj(Y)[None])
    # Y^B = -i (phi_hat dY/dtheta - theta_hat (i M / sin theta) Y) / sqrt(L (L + 1))
    yb_th = -1j * (-(1j * M / np.sin(T)) * Y) / math.sqrt(L * (L + 1))
    yb_ph = -1j * dY / math.sqrt(L * (L + 1))
    mm = np.sum(src["W"] * src["r"] ** L * (src["j"][1] * np.conj(yb_th)[None] + src["j"][2] * np.conj(yb_ph)[None]))
    return q, mm


def cmass(L):
    return 4 * np.pi * (L + 1) * (L + 2) / ((L - 1) * L * dfact(2 * L + 1) ** 2)


def ccurr(L):
    return 16 * np.pi * (L + 2) / ((L - 1) * dfact(2 * L + 1) ** 2)


def transition_K(sa, sb, tol=1e-9):
    """遷移 a <-> b の係数 K のリスト [(L, "mass" | "current", K)]。交差項の二つの成分(M = m_a - m_b と、その複素共役の -M)の和で、
    時間平均した放射は一つの成分の 2 倍になる。"""
    src = cross_source(sa, sb)
    M = sa[2] - sb[2]
    out = []
    for L in range(max(2, abs(M)), sa[1] + sb[1] + 3):
        q, mm = moments(src, L, M)
        km, kc = 2 * cmass(L) * abs(q) ** 2, 2 * ccurr(L) * abs(mm) ** 2
        if km > tol:
            out.append((L, "mass", float(km)))
        if kc > tol:
            out.append((L, "current", float(kc)))
    return out


# ---------- 多重極の式の規格化を、直交座標の四重極の式で確かめる ----------
def cart(src):
    T, P, r = src["T"][None], src["P"][None], src["r"]
    x = np.stack([r * np.sin(T) * np.cos(P), r * np.sin(T) * np.sin(P), r * np.cos(T) * np.ones_like(P)])
    er = np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T) * np.ones_like(P)])
    et = np.stack([np.cos(T) * np.cos(P), np.cos(T) * np.sin(P), -np.sin(T) * np.ones_like(P)])
    ep = np.stack([-np.sin(P), np.cos(P), np.zeros_like(P)]) * np.ones_like(T)
    jc = src["j"][0][None] * er + src["j"][1][None] * et + src["j"][2][None] * ep
    return x, jc


def part_norm():
    """L = 2 の放射を、(i) Thorne の多重極の式(このファイルの cmass・ccurr と moments)、(ii) 直交座標の四重極の式
    P = G/5 <Q'''_ij Q'''_ij>(Q_ij = int rho (x_i x_j - delta_ij r^2/3))、P = 16 G/45 <J'''_ij J'''_ij>(J_ij = int rho の流れで作る
    x_i (x cross j)_j の対称で跡のない部分)で計算して比べる。源は準位の交差項そのもの。時間平均は、exp(-i Omega t) の係数 A と
    その複素共役の和の源について <(A e^{-i Omega t} + c.c.)_ij (同)_ij> = 2 sum |A_ij|^2。Omega^6 は両方に共通なので落とす。"""
    rows = []
    for sa, sb in (((4, 3, 3), (2, 1, 1)), ((3, 2, 2), (2, 1, 1)), ((4, 3, 3), (3, 2, 2)), ((5, 4, 4), (3, 2, 2)), ((4, 2, 2), (4, 3, 3)), ((5, 3, 3), (3, 1, 1)), ((4, 1, 1), (2, 1, 1))):
        src = cross_source(sa, sb)
        x, jc = cart(src)
        W = src["W"]
        M = sa[2] - sb[2]
        q, mm = moments(src, 2, M)
        p_mass_sph, p_curr_sph = 2 * cmass(2) * abs(q) ** 2, 2 * ccurr(2) * abs(mm) ** 2
        r2 = np.sum(x * x, axis=0)
        Q = np.array([[np.sum(W * src["rho"] * (x[i] * x[k] - (i == k) * r2 / 3.0)) for k in range(3)] for i in range(3)])
        p_mass_cart = 2 * np.sum(np.abs(Q) ** 2) / 5.0
        Lc = np.stack([x[1] * jc[2] - x[2] * jc[1], x[2] * jc[0] - x[0] * jc[2], x[0] * jc[1] - x[1] * jc[0]])       # x cross j
        A = np.array([[np.sum(W * x[i] * Lc[k]) for k in range(3)] for i in range(3)])
        J = 0.5 * (A + A.T)
        J = J - np.eye(3) * np.trace(J) / 3.0
        p_curr_cart = 2 * 16.0 / 45.0 * np.sum(np.abs(J) ** 2)
        rows.append(dict(a=list(sa), b=list(sb), mass_spherical=float(p_mass_sph), mass_cartesian=float(p_mass_cart), current_spherical=float(p_curr_sph),
                         current_cartesian=float(p_curr_cart),
                         mass_ratio=float(p_mass_sph / p_mass_cart) if p_mass_cart > 1e-12 else None,
                         current_ratio=float(p_curr_sph / p_curr_cart) if p_curr_cart > 1e-12 else None))
        print(rows[-1], flush=True)
    # 規格化と直交性(数値積分の確かめ)
    chk = []
    for n, l in ((2, 1), (4, 3), (5, 2), (9, 8), (8, 4)):
        r, w_r, *_ = grids(n, n)
        R, dR = radial(n, l, r)
        chk.append(dict(n=n, l=l, norm=float(np.sum(w_r * r ** 2 * R ** 2))))
    out = dict(rows=rows, radial_norm=chk, max_dev_mass=float(max(abs(r["mass_ratio"] - 1) for r in rows if r["mass_ratio"])),
               max_dev_current=float(max(abs(r["current_ratio"] - 1) for r in rows if r["current_ratio"])))
    save_part("norm", out)
    print({k: v for k, v in out.items() if k != "rows"})


def save_part(key, val):
    path = os.path.join(OUT, "e37.json")
    d = json.load(open(path)) if os.path.exists(path) else {}
    d[key] = val
    json.dump(d, open(path, "w"), indent=1, default=float)


# ---------- 公開コードの値 ----------
def pairs():
    return [(a, b) for i, a in enumerate(LEVELS) for b in LEVELS[i:]]


def part_dump(spin=0.5):
    os.makedirs(os.path.join(OUT, "work"), exist_ok=True)
    inp = os.path.join(OUT, "work", "e37_gw_pairs.txt")
    with open(inp, "w") as fo:
        for a, b in pairs():
            fo.write("%d %d %d %d %d %d\n" % (a + b))
    import e30_wm_code as W
    cmd = ["julia", "--project=" + W.ENV, os.path.join(HERE, "e37_gw_wm.jl"), inp, WMTXT, repr(spin)] + [repr(a) for a in ALPHAS]
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", JULIA_NUM_THREADS="1")
    env.pop("WM_SRC_DIR", None)
    subprocess.run(cmd, check=True, env=env)


def read_wm():
    d = {}
    for ln in open(WMTXT):
        f = ln.rstrip("\n").split("\t")
        if f[0] == "alphas":
            d["alphas"] = [float(x) for x in f[1].split()]
            continue
        key = tuple(int(x) for x in f[1].split())
        e = d.setdefault(key, dict(tr=[]))
        if f[0] == "tr_channel":
            L, kind, K = f[2].split()
            e["tr"].append((int(L), kind, float(K)))
        elif f[0] in ("ann_leading", "ann_literature"):
            e[f[0]] = None if f[2] == "none" else (float(f[2].split()[0]), int(f[2].split()[1]))
        else:
            e[f[0]] = [float(x) for x in f[2].split()]
    return d


def part_tr():
    wm = read_wm()
    rows = []
    for a, b in pairs():
        if a == b:
            continue
        mine = {(L, k): K for L, k, K in transition_K(a, b)}
        theirs = {(L, k): K for L, k, K in wm[a + b]["tr"]}
        for key in sorted(set(mine) | set(theirs)):
            km, kt = mine.get(key), theirs.get(key)
            rows.append(dict(a=list(a), b=list(b), L=key[0], kind=key[1], K=km, ratio_public_over_this=(kt / km) if (km and kt) else None, only="this" if kt is None else ("public" if km is None else None)))
    r = np.array([x["ratio_public_over_this"] for x in rows if x["ratio_public_over_this"] is not None])
    out = dict(pairs=len([1 for a, b in pairs() if a != b]), channels=len(rows), compared=int(len(r)), only_this=[x for x in rows if x["only"] == "this"], only_public=[x for x in rows if x["only"] == "public"],
               max_abs_dev=float(np.abs(r - 1).max()), median_abs_dev=float(np.median(np.abs(r - 1))), n_within_1e6=int((np.abs(r - 1) < 1e-6).sum()), n_within_1e3=int((np.abs(r - 1) < 1e-3).sum()),
               worst=sorted([x for x in rows if x["ratio_public_over_this"] is not None], key=lambda x: -abs(x["ratio_public_over_this"] - 1))[:8], rows=rows)
    save_part("transitions", out)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


# ---------- 消滅: 平らな時空の放射の式 ----------
def grad_parts(n, l, m, th, ph):
    """grad psi_nlm = R'(r) U(Omega) + (R(r)/r) V(Omega) の、角度の部分 U・V(直交座標の 3 成分、形は (3, theta, phi))。"""
    Y, dY, T, P = ylm(l, m, th, ph)
    er = np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)])
    et = np.stack([np.cos(T) * np.cos(P), np.cos(T) * np.sin(P), -np.sin(T)])
    ep = np.stack([-np.sin(P), np.cos(P), np.zeros_like(P)])
    U = Y[None] * er
    V = dY[None] * et + (1j * m * Y / np.sin(T))[None] * ep
    return U, V


def annihilation_flat(sa, sb, alpha, nth_k=48):
    """準位の対 a・b の消滅の率(公開コードと同じ単位: du_a/dtau = - rate u_a u_b、a = b なら -2 rate u_a^2)を、平らな時空の放射の式
    dP/dOmega = (G Omega^2 / pi) Lambda_{ij,lm} T~*_ij T~_lm(Weinberg)から計算する。源は S_ij = d_i psi_a d_j psi_b(a != b なら i <-> j を
    足す)、波数は kappa = k a0 = 2/alpha(振動数 2 mu)。rate = alpha^6 F / (2 pi)、F = int dOmega_k |S~^TT|^2(Bohr 単位)。
    S~(k) は、exp(-i k.x) を球面波で展開し、角度は数値積分、動径は細かい Gauss-Legendre で積分する(閉じた式を使わない)。"""
    from scipy.special import spherical_jn
    (na, la, ma), (nb, lb, mb) = sa, sb
    kappa = 2.0 / alpha
    beta = 1.0 / na + 1.0 / nb
    rmax = 70.0 / beta
    nr = int(max(600, 14 * kappa * rmax / (2 * np.pi)))
    x, w = np.polynomial.legendre.leggauss(nr)
    r = 0.5 * rmax * (x + 1.0)
    wr = 0.5 * rmax * w
    Ra, dRa = radial(na, la, r)
    Rb, dRb = radial(nb, lb, r)
    ct, wt = np.polynomial.legendre.leggauss(NTH)
    th = np.arccos(ct)
    ph = np.arange(NPH) * 2 * np.pi / NPH
    Wang = wt[:, None] * (2 * np.pi / NPH) * np.ones((1, NPH))
    Ua, Va = grad_parts(na, la, ma, th, ph)
    Ub, Vb = grad_parts(nb, lb, mb, th, ph)
    rad = [dRa * dRb, dRa * Rb / r, Ra / r * dRb, Ra * Rb / r ** 2]                                 # 動径の 4 つの組
    ang = [np.einsum("iab,jab->ijab", A, B) for A, B in ((Ua, Ub), (Ua, Vb), (Va, Ub), (Va, Vb))]   # 角度の 4 つのテンソル
    Jmax = la + lb + 2
    ctk, wtk = np.polynomial.legendre.leggauss(nth_k)
    thk = np.arccos(ctk)
    S = np.zeros((nth_k, 3, 3), complex)                    # S~_ij(k)、k の向きは (theta_k, phi_k = 0)
    for J in range(Jmax + 1):
        jJ = spherical_jn(J, kappa * r)
        I = [np.sum(wr * r ** 2 * jJ * f) for f in rad]
        for M in range(-J, J + 1):
            if abs(M + ma + mb) > 2:                        # int dOmega Y_JM(x) (grad psi_a grad psi_b) は、M = -(m_a + m_b) の前後 2 だけが残る
                continue
            YJM = sph_harm_y(J, M, *np.meshgrid(th, ph, indexing="ij"))
            a_t = [np.sum(Wang[None, None] * YJM[None, None] * t, axis=(2, 3)) for t in ang]       # 角度の積分(式の Y_JM(x) との積)
            A = sum(I[t] * a_t[t] for t in range(4))
            if not np.any(np.abs(A) > 0):
                continue
            Yk = np.conj(sph_harm_y(J, M, thk, np.zeros_like(thk)))
            S += 4 * np.pi * (-1j) ** J * Yk[:, None, None] * A[None]
    if sa != sb:
        S = S + np.transpose(S, (0, 2, 1))
    F = 0.0
    for q in range(nth_k):
        k = np.array([np.sin(thk[q]), 0.0, np.cos(thk[q])])
        Pm = np.eye(3) - np.outer(k, k)
        Tt = Pm @ S[q] @ Pm
        Tt = Tt - 0.5 * Pm * np.trace(Tt)
        F += wtk[q] * 2 * np.pi * float(np.sum(np.abs(Tt) ** 2))
    return alpha ** 6 * F / (2 * np.pi)


ANN_LEVELS = [(2, 1, 1), (3, 1, 1), (3, 2, 2), (4, 1, 1), (4, 2, 2), (4, 3, 3), (5, 2, 2), (5, 3, 3), (5, 4, 4), (7, 6, 6)]
ANN_ALPHAS = [0.2, 0.3, 0.4, 0.5]


def _ann_one(args):
    sa, sb, al = args
    return sa, sb, al, annihilation_flat(sa, sb, al)


def part_ann(nproc=3):
    """消滅の率を、(i) このノートの数値積分、(ii) 公開コードの有限の alpha での値(ann_flat)で比べる。あわせて、公開コードが解くときに使う
    主要項 C alpha^p が、公開コード自身の有限の alpha での値とどれだけちがうかを出す(l = 1 どうしの対は、公開コードが文献の係数に替える)。"""
    import multiprocessing as mp
    wm = read_wm()
    al_wm = wm["alphas"]
    prs = [(a, b) for i, a in enumerate(ANN_LEVELS) for b in ANN_LEVELS[i:]]
    jobs = [(a, b, al) for a, b in prs for al in ANN_ALPHAS]
    with mp.Pool(nproc) as pool:
        res = pool.map(_ann_one, jobs, chunksize=4)
    mine = {(a, b, al): v for a, b, al, v in res}
    rows = []
    for a, b in prs:
        e = wm[a + b]
        C, p = e["ann_leading"]
        for al in ANN_ALPHAS:
            flat_pub = e["ann_flat"][al_wm.index(al)]
            v = mine[(a, b, al)]
            rows.append(dict(a=list(a), b=list(b), alpha=al, rate_this=v, ratio_public_flat_over_this=flat_pub / v if v > 0 else None,
                             leading_over_flat_public=(C * al ** p) / flat_pub if flat_pub > 0 else None, literature=e["ann_literature"] is not None, p=p))
        print(a, b, "p", p, " ".join("a=%.1f: %.6f (lead/flat %.2f)" % (r["alpha"], r["ratio_public_flat_over_this"], r["leading_over_flat_public"]) for r in rows[-len(ANN_ALPHAS):]), flush=True)
    x = np.array([r["ratio_public_flat_over_this"] for r in rows])
    lf = np.array([r["leading_over_flat_public"] for r in rows if not r["literature"]])
    out = dict(pairs=len(prs), alphas=ANN_ALPHAS, compared=len(x), max_abs_dev=float(np.abs(x - 1).max()), median_abs_dev=float(np.median(np.abs(x - 1))),
               n_within_1e3=int((np.abs(x - 1) < 1e-3).sum()), n_within_1e2=int((np.abs(x - 1) < 1e-2).sum()),
               leading_over_flat={str(al): dict(median=float(np.median([r["leading_over_flat_public"] for r in rows if r["alpha"] == al and not r["literature"]])),
                                                min=float(min(r["leading_over_flat_public"] for r in rows if r["alpha"] == al and not r["literature"])),
                                                max=float(max(r["leading_over_flat_public"] for r in rows if r["alpha"] == al and not r["literature"]))) for al in ANN_ALPHAS},
               rows=rows)
    save_part("annihilation", out)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    if part == "norm":
        part_norm()
    elif part == "dump":
        part_dump()
    elif part == "tr":
        part_tr()
    elif part == "ann":
        part_ann(int(sys.argv[2]) if len(sys.argv) > 2 else 3)
    else:
        raise SystemExit(__doc__)
