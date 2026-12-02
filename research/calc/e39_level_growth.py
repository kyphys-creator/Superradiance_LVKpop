"""E39: 計算から除いた準位が、解の中で育つかどうかを、準位ごとに調べる(2026-11-30、ユーザー「なんで一部の準位を除いていいと思ってるわけ?」
→ 除いてよいのは最後まで空のままの準位だけで、空のままかどうかは確かめる必要がある。ユーザー「おすすめで」= 準位ごとに調べる)。

考え方: 有限個の準位で解いた解(背景)がある。除いた準位 k の占有 u_k は小さいので、k の式は u_k について線形になる:
    d u_k / d tau = [ g_SR + g_gain - g_loss - g_GW ] u_k - q u_k^2 + g_gain u_q        (u_k >= u_q。種より下には行かない)
  g_SR   = 超放射の率(負なら BH への吸収)
  g_gain = sum_{a <= b} gamma(a x b -> k x X) u_a u_b       背景の準位の対 a・b が k を作る過程(X は BH か無限遠)
  g_loss = sum_{b, c} gamma(k x b -> c x X) u_b u_c           k が背景の準位 b と組んで、背景の準位 c に移る過程
  g_GW   = sum_j Gamma_tr(k -> j) u_j                         k から、振動数の低い背景の準位 j への重力波の遷移(行き先の占有に比例)
           振動数の高い背景の準位 j から k への遷移は、逆に k を増やす(g_gain に足す)
  q      = 2 sum_c gamma(k x k -> c x X) u_c                 k どうしが組んで、背景の準位 c に移る過程(k が 2 個減る)。u_k の二乗の項。
           自己相互作用で作られる準位は、育つとこの項で頭打ちになる(BGLS の 211 と 322 のつり合いと同じ形)。育ち方が大きい準位にだけ入れる
  u_q = 1/(G M0^2) は量子ゆらぎの種、tau = mu t。
背景の u_j(t)・alpha(t)・スピンに沿って積分し、L_k = ln(u_k/u_q) を出す。同じ計算を、背景に入っている小さい準位にも当てて、背景の解の
実際の占有と比べる(方法の確かめ)。除いた準位が、背景のいちばん大きい準位の GROW 倍に届くなら「育つ」。

占有の規格化(公開コードの決まり。solve_system_unified.jl の注記): 解の u は N/(G M0^2)(M0 は初めの BH の質量)。率は、その時刻の質量 M での
N/(G M^2) について書かれているので、占有が p 個掛かる項は (M0/M)^(2(p-1)) 倍になる。上の式では、g_GW が (M0/M)^2 倍、g_gain・g_loss が (M0/M)^4 倍。

率(どれもこのノートの側の計算。公開コードの率は使わない):
  超放射: l = m <= SR_EXACT_M の準位は、Leaver の連分数法(leaver.bound_state_mp、多倍長)の厳密な値。背景の (alpha, スピン) の台地ごとに
          「厳密な値 / 主要項の式」を求め、主要項の式(sr.gamma_over_mu)に掛ける。ほかの準位は主要項の式(alpha = 0.4 で 2 倍ほど小さい)。
  自己相互作用: hyd.py(水素型の波動関数、alpha の主要項)。gamma/mu = kappa alpha^11 r+ s4(BH)、kappa alpha^7 r+ s4(共鳴)、
          kappa alpha^8 s4(無限遠)、s4 = (M_pl/f)^4。相対論的な補正は入れない。
  重力波の遷移: e37_gw_rates.py の多重極の係数(公開コードの値と 11 桁で一致を確かめたもの)と、準位の振動数の alpha の展開。
背景は公開コード(Witte & Mummery)の N_max = 8 の解(E35 の 60 点。Refs/code/wm_runs_pts/pid<番号>/N8)。

  python3 e39_level_growth.py scan [並列] [pid,...|all] [背景の名前] [Teukolsky の表の場所]
                                                    (a) 背景に入っている小さい準位で方法を確かめ、(b) 除いた準位を調べる。背景の名前と表の場所を
                                                    渡すと、その背景(例: N8kerr)と Teukolsky の率で調べる(結果は out/work/e39_<名前>)
  python3 e39_level_growth.py summary [背景の名前]   集計(出力 out/e39.json。名前を渡すと out/e39_<名前>.json)
  python3 e39_level_growth.py point <pid> [背景の名前] [Teukolsky の表の場所]   一つの点だけ(例: point 176 N8rel <gw_kerr の場所>)
  python3 e39_level_growth.py curve <pid> <n-l-m> ...   背景に入っている準位の、見積もりと実際の育ち方(年齢・頭打ちの高さ)
  python3 e39_level_growth.py massnorm [pid]          占有の規格化を入れたとき・入れないときの比べ
途中の結果は out/work/e39/pid<番号>.json、率の控えは out/work/e39_kappa.json・e39_srfac.json。
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out")
WORK = os.path.join(OUT, "work", "e39")
KCACHE = os.path.join(OUT, "work", "e39_kappa.json")
FCACHE = os.path.join(OUT, "work", "e39_srfac.json")
import e35_wm_points as E35  # noqa: E402
import si  # noqa: E402
import sr  # noqa: E402

P_REL = 1e-6          # 背景の準位として数えるのは、占有の最大が、全部の準位の最大のこの倍以上のもの
GROW = 1e-3           # 「育つ」: u_k が、その時刻のいちばん大きい背景の準位のこの倍に達する(そこから先は線形の扱いが使えない)
NEAR = 20.0           # 「近い」: 育つ所まで、あと e 倍でこの回数より少ない
LOSS_WITHIN = 60.0    # 減る過程(g_loss)を入れて解き直すのは、入れないときに育つ所まで e 倍でこの回数より近い準位だけ
REL_FLOOR = 1e-6      # 比べる相手の底上げ(背景がまだ育っていない時刻のため)
SR_EXACT_M = 4        # l = m がこれ以下の準位は、超放射の率を連分数法で厳密に出す
N_FULL = 12           # n がここまでは、l・m を尽くして調べる
LADDER_N = [13, 14, 15, 16, 18, 20, 24, 28, 32]   # それより上は、l = m <= SR_EXACT_M の列だけ
REF_TIMES = [1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10]   # 厳密な超放射の率を求める背景の状態を拾う年齢(yr)


def read_run(d):
    fs = glob.glob(os.path.join(d, "States_*.dat"))
    if not fs:
        return None
    bn = os.path.basename(fs[0])[7:]
    t = np.loadtxt(os.path.join(d, "Time_" + bn))
    return dict(t=t, chi=np.loadtxt(os.path.join(d, "Spin_" + bn)), M=np.loadtxt(os.path.join(d, "MassBH_" + bn)),
                modes=[tuple(int(x) for x in r[:3]) for r in np.loadtxt(os.path.join(d, "Modes_" + bn))], u=np.loadtxt(fs[0]))


def label(k):
    return "%d%d%d" % k if max(k) < 10 else "%d-%d-%d" % k


# ---------- 率 ----------
def _key(i, j, k):
    return "%d,%d,%d|%d,%d,%d|%d,%d,%d" % (i + j + k)


def _load(path):
    return json.load(open(path)) if os.path.exists(path) else {}


def need_bh(a, b, k):
    """a x b -> k x BH が主要項で 0 でない条件(角度の積分): m_k = m_a + m_b、|l_a - l_b| <= l_k <= l_a + l_b、l の和が偶数。"""
    return k[2] == a[2] + b[2] and abs(a[1] - b[1]) <= k[1] <= a[1] + b[1] and (a[1] + b[1] + k[1]) % 2 == 0


def kappa_table(triples):
    """triples [(i, j, k)] の係数(hyd、主要項)。控え(このプロセスの中だけ)になければ計算する。束縛(BH)の過程で角度の条件を満たさないものは 0。"""
    import hyd
    import kinn
    out = {}
    for (i, j, k) in triples:
        key = _key(i, j, k)
        if key in _K:
            out[key] = _K[key]
        elif hyd.energy(i, j, k) > 0 and not need_bh(i, j, k):
            out[key] = _K[key] = [0.0, None, None]
        else:
            _, kap, kind, n = kinn._proc_job((i, j, k))
            out[key] = _K[key] = [kap, kind, n]
            _KNEW[key] = _K[key]
    return out


_K, _KNEW, _F, _FNEW, _TRK = {}, {}, {}, {}, {}


def coef(entry, alpha, chi, s4):
    kap, kind, _ = entry
    if not kind or kap == 0:
        return 0.0 * alpha
    if kind == "BH":
        return kap * alpha ** 11 * sr.rplus(chi) * s4
    if kind == "BHres":
        return kap * alpha ** 7 * sr.rplus(chi) * s4
    return kap * alpha ** 8 * s4


class KerrTables:
    """公開コードの Teukolsky の表(gw_kerr_build.jl が作る <種類>_<準位>_<準位>.dat)を読む。遷移の対ごとに ln(Kerr / 平らな時空) と、地平線へ
    流れる割合 h = Gamma_H / Gamma_kerr を (ln alpha, スピン) の上で補間する。準位ごとに、Leaver の振動数と alpha の展開の差も補間する
    (表に出てくる準位だけ)。公開コードの解き手(--gw_model rel)と同じ使い方: 遷移の率 = 平らな時空の多重極の式(振動数の差は、二つの準位とも
    Leaver の値があればそれ、なければ展開)x Kerr の比 x (1 + h)。表のない対は比 1・h = 0。補間のしかたは公開コードと同じではない(線形)。"""

    def __init__(self, d):
        import re
        from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
        self.dir = d
        self.pair, lev = {}, {}
        for f in sorted(os.listdir(d)):
            m = re.match(r"tr_(\d+)-(\d+)-(\d+)_(\d+)-(\d+)-(\d+)\.dat$", f)
            if not m:
                continue
            g = [int(x) for x in m.groups()]
            a, b = tuple(g[:3]), tuple(g[3:])
            rows = []
            for ln in open(os.path.join(d, f)):
                if ln.startswith("#") or not ln.strip():
                    continue
                c = ln.split()
                try:
                    v = [float(x) for x in c[:11]]
                except ValueError:
                    continue
                st = c[13] if len(c) > 13 else "ok"
                if st in ("ok", "broad") and np.isfinite(v[4]) and v[4] > 0:
                    rows.append(v)
            if len(rows) < 4:
                continue
            r = np.array(rows)
            X = np.column_stack([np.log(r[:, 0]), r[:, 1]])
            h = np.where(np.isfinite(r[:, 10]) & (r[:, 2] != 0), r[:, 10] / r[:, 2], 0.0)
            self.pair[(a, b)] = (LinearNDInterpolator(X, np.log(r[:, 4])), NearestNDInterpolator(X, np.log(r[:, 4])), LinearNDInterpolator(X, h), NearestNDInterpolator(X, h))
            for s_, col in ((a, 6), (b, 7)):
                lev.setdefault(s_, []).append(np.column_stack([r[:, 0], r[:, 1], r[:, col] - sr.omega_over_mu(r[:, 0], s_[0], s_[1], s_[2], r[:, 1])]))
        self.lev = {}
        for s_, parts in lev.items():
            p = np.concatenate(parts)
            p = p[np.isfinite(p[:, 2])]
            _, iu = np.unique(np.round(p[:, :2], 8), axis=0, return_index=True)
            p = p[iu]
            X = np.column_stack([np.log(p[:, 0]), p[:, 1]])
            self.lev[s_] = (LinearNDInterpolator(X, p[:, 2]), NearestNDInterpolator(X, p[:, 2]))

    @staticmethod
    def _ev(lin, near, alpha, chi):
        X = np.column_stack([np.log(alpha), chi])
        v = lin(X)
        bad = ~np.isfinite(v)
        if bad.any():
            v[bad] = near(X[bad])
        return v

    def omega(self, s_, alpha, chi):
        """準位の振動数 / mu。表にあれば Leaver の値(展開 + 表の差)、なければ None。"""
        if s_ not in self.lev:
            return None
        return sr.omega_over_mu(alpha, s_[0], s_[1], s_[2], chi) + self._ev(*self.lev[s_], alpha, chi)

    def factor(self, k, j, alpha, chi):
        """遷移 k <-> j の (Kerr の比) x (1 + h)。表がなければ 1。"""
        key = (k, j) if (k, j) in self.pair else ((j, k) if (j, k) in self.pair else None)
        if key is None:
            # 表があるのは列(l = m)の n <= KERR_N_TOP まで。その上の n は、同じ列の n = KERR_N_TOP の表の比で代える
            # (比は n とともに一定の値に近づく。n = 11 と 12 の差は 0.5% より小さい。E40 の表で確かめた)
            hi, lo = (k, j) if k[0] >= j[0] else (j, k)
            if hi[1] == hi[2] and hi[0] > KERR_N_TOP:
                sub = ((KERR_N_TOP, hi[1], hi[2]), lo)
                key = sub if sub in self.pair else (sub[::-1] if sub[::-1] in self.pair else None)
            if key is None:
                return np.ones_like(alpha), False
        l1, n1, l2, n2 = self.pair[key]
        return np.exp(self._ev(l1, n1, alpha, chi)) * (1.0 + self._ev(l2, n2, alpha, chi)), True


KERR_N_TOP = 12       # Teukolsky の遷移の表を作った、列の準位の n の上限(E40)
KERR = None           # KerrTables を入れると、重力波の遷移に Teukolsky の表を使う(None なら平らな時空の式)
MASSNORM = True       # False にすると、占有の規格化 (M0/M)^(2(p-1)) を入れない(入れないと合わないことを見るため)


def gw_loss_coef(k, j, alpha, chi):
    """重力波の遷移 k -> j(omega_k > omega_j)の率 / mu。omega_k <= omega_j なら 0。KERR があれば Teukolsky の表の比を掛ける。"""
    import e37_gw_rates as E37
    if (k, j) not in _TRK:
        _TRK[(k, j)] = E37.transition_K(k, j)
    wk = wj = None
    if KERR is not None:
        wk, wj = KERR.omega(k, alpha, chi), KERR.omega(j, alpha, chi)
    if wk is None or wj is None:                                   # 公開コードと同じ: 両方に Leaver の値があるときだけ使う
        wk, wj = sr.omega_over_mu(alpha, k[0], k[1], k[2], chi), sr.omega_over_mu(alpha, j[0], j[1], j[2], chi)
    d = wk - wj
    out = np.zeros_like(alpha)
    for L, kind, K in _TRK[(k, j)]:
        out = out + K * alpha ** ((2 if kind == "mass" else 4) - 2 * L) * np.where(d > 0, d, 0.0) ** (2 * L + 1)
    if KERR is not None:
        out = out * KERR.factor(k, j, alpha, chi)[0]
    return out


def sr_factor(k, alpha, chi):
    """厳密な超放射の率 / 主要項の式((alpha, スピン) を 4 桁に丸めて控える)。臨界のごく近くや、解けないときは None。"""
    import leaver
    a, c = round(float(alpha), 4), round(float(chi), 4)
    key = "%d,%d,%d|%.4f|%.4f" % (k + (a, c))
    if key not in _F:
        lo = float(sr.gamma_over_mu(a, c, k[0], k[1], k[2], norm=sr.NORM_N))
        val = None
        try:
            w = leaver.bound_state_mp(a, c, k[0], k[1], k[2])
            ex = 2.0 * float(w.imag) / a
            if lo != 0 and abs(float(w.real) / a - sr.omega_over_mu(a, k[0], k[1], k[2], c)) < 0.01 and ex / lo > 0:
                val = ex / lo
        except Exception:                            # noqa: BLE001
            val = None
        _F[key] = _FNEW[key] = val
    return _F[key]


# ---------- 背景 ----------
def background(pt, name="N8"):
    run = read_run(E35.run_dir(pt, name))
    if run is None:
        return None
    t, u = run["t"], run["u"]
    ok = np.concatenate([[True], np.diff(t) > 0])
    t, u, chi, M = t[ok], u[:, ok], run["chi"][ok], run["M"][ok]
    umax = u.max(axis=1)
    P = [int(i) for i in np.argsort(-umax) if umax[i] >= P_REL * umax.max()]
    udom = u.max(axis=0)
    return dict(t=t, tau=t * pt["mu"] / sr.HBAR_EVS * sr.YR, u=u, chi=chi, alpha=pt["alpha"] * M / M[0], mr=(M[0] / M) ** 2 if MASSNORM else np.ones_like(M), modes=run["modes"], P=P,
                s4=(si.MPL_GEV / pt["f"]) ** 4, uq=float(u[:, 0].min()), udom=udom, ltrig=np.log(GROW * np.maximum(udom, REL_FLOOR * udom.max()) / float(u[:, 0].min())))


def ref_states(bg):
    """厳密な超放射の率を求める状態: REF_TIMES の年齢での (alpha, スピン)。各時刻は、いちばん近い状態の値を使う。"""
    idx = sorted({int(min(np.searchsorted(bg["t"], T), len(bg["t"]) - 1)) for T in REF_TIMES if T <= bg["t"][-1]})
    st = [(round(float(bg["alpha"][i]), 4), round(float(bg["chi"][i]), 4)) for i in idx]
    uniq = sorted(set(st))
    d = np.array([[abs(bg["alpha"] - a) / 0.01 + abs(bg["chi"] - c) / 0.01] for a, c in uniq])[:, 0, :]
    return uniq, np.argmin(d, axis=0)


def _step(L0, r, Q, G, dt):
    """du/dtau = r u - Q u^2 + G(u は種の単位、L = ln u)を dt だけ進める。r u - Q u^2 は閉じた解、G は u が小さいときだけ効くので別に足す。"""
    x = r * dt
    if Q <= 0:
        L1 = L0 + x
    elif abs(x) < 1e-12:
        L1 = L0 - np.log1p(Q * np.exp(min(L0, 700.0)) * dt)
    elif r > 0:
        L1 = np.log(r) - np.log(Q + (r * np.exp(-min(L0, 700.0)) - Q) * np.exp(-min(x, 700.0)))
    else:
        L1 = L0 + x - np.log1p((Q * np.exp(min(L0, 700.0)) / r) * np.expm1(max(x, -700.0)))
    if G > 0 and L0 < 60.0:
        if abs(x) < 1e-8:
            src = np.log(G * dt)
        elif x > 0:
            src = np.log(G) + min(x, 700.0) + np.log1p(-np.exp(-x)) - np.log(r)
        else:
            src = np.log(G) + np.log1p(-np.exp(x)) - np.log(-r)
        L1 = np.logaddexp(L1, src)
    return max(L1, 0.0)


def level_L(bg, k, others, exact=True, with_loss=True, with_quench=False):
    """準位 k の L(t) = ln(u_k/u_q) を、背景の準位 others(k を除く)を相手に積分する。返り値 (L, 内訳)。
    with_loss = False は、自己相互作用で k が減る過程 g_loss を入れない(育ち方の上限。無限遠への過程の係数は計算が重いので、
    まずこれでふるい、育つ所に近い準位だけ g_loss を入れて解き直す)。"""
    a_, c_, tau, mr, s4 = bg["alpha"], bg["chi"], bg["tau"], bg["mr"], bg["s4"]
    U = {j: bg["u"][bg["modes"].index(j)] * mr for j in others}                     # 率に入る占有(その時刻の質量での規格化)
    g_sr = sr.gamma_over_mu(a_, c_, k[0], k[1], k[2], norm=sr.NORM_N)
    fac_used = None
    if exact and k[1] == k[2] and k[2] <= SR_EXACT_M:
        uniq, which = ref_states(bg)
        f = np.array([sr_factor(k, a, c) or np.nan for a, c in uniq])
        if np.isfinite(f).any():
            f = np.where(np.isfinite(f), f, np.nanmedian(f))
            g_sr = g_sr * f[which]
            fac_used = [float(x) for x in f]
    tri_g = [(a, b, k) for ia, a in enumerate(others) for b in others[ia:]]
    tri_l = [((k, b) if k <= b else (b, k)) + (c,) for b in others for c in others if c != b] if with_loss else []
    tab = kappa_table(tri_g + tri_l)
    g_gain = np.zeros_like(a_)
    top = []
    for (a, b, _) in tri_g:
        e = tab[_key(a, b, k)]
        if e[1] and e[0] != 0:
            term = coef(e, a_, c_, s4) * U[a] * U[b]
            g_gain = g_gain + term
            top.append((float(np.trapezoid(term, tau)), "%s x %s (%s)" % (label(a), label(b), e[1])))
    g_loss = np.zeros_like(a_)
    for tr in tri_l:
        e = tab[_key(*tr)]
        if e[1] and e[0] != 0:
            b = tr[1] if tr[0] == k else tr[0]
            g_loss = g_loss + coef(e, a_, c_, s4) * U[b] * U[tr[2]]
    g_gw = np.zeros_like(a_)
    g_gwin = np.zeros_like(a_)
    for j in others:
        g_gw = g_gw + gw_loss_coef(k, j, a_, c_) * U[j]            # k -> j(k が上): k が減る
        g_gwin = g_gwin + gw_loss_coef(j, k, a_, c_) * U[j]        # j -> k(j が上): k が増える(k の占有に比例する。種からの分も同じ率)
    r = g_sr + g_gain + g_gwin - g_loss - g_gw
    g_gain = g_gain + g_gwin                                       # 種 u_q からの立ち上がりにも効く分
    Q = np.zeros_like(a_)
    if with_quench:                                                # k x k -> c x X(c は背景の準位)
        tq = kappa_table([(k, k, c) for c in others])
        for c in others:
            e = tq[_key(k, k, c)]
            if e[1] and e[0] != 0:
                Q = Q + 2.0 * coef(e, a_, c_, s4) * U[c] * mr * bg["uq"]
    L = np.zeros(len(tau))
    for i in range(len(tau) - 1):
        L[i + 1] = _step(L[i], 0.5 * (r[i] + r[i + 1]), 0.5 * (Q[i] + Q[i + 1]), 0.5 * (g_gain[i] + g_gain[i + 1]), tau[i + 1] - tau[i])
    info = dict(with_loss=with_loss, with_quench=with_quench, quench=bool(np.any(Q > 0)), sr=float(np.trapezoid(np.maximum(g_sr, 0), tau)), gain=float(np.trapezoid(g_gain, tau)), loss=float(np.trapezoid(g_loss, tau)), gw=float(np.trapezoid(g_gw, tau)),
                top_gain=[x[1] for x in sorted(top, reverse=True)[:2]], sr_factor=fac_used)
    return L, info


def one_point(pid, name="N8", kerr_dir=None, work=None):
    """一つの点: 方法の確かめ(背景に入っている小さい準位)と、除いた準位の調べ。結果を out/work/e39/pid<番号>.json に書く。
    name は背景の解の名前(E35 の実行の場所)、kerr_dir は Teukolsky の表の場所(None なら平らな時空の式)、work は結果を書く場所。"""
    global KERR
    _K.update(_load(KCACHE))
    _F.update(_load(FCACHE))
    if kerr_dir is not None and (KERR is None or KERR.dir != kerr_dir):
        KERR = KerrTables(kerr_dir)
    pt = [p for p in E35.points() if p["pid"] == pid][0]
    bg = background(pt, name)
    modes, P = bg["modes"], [bg["modes"][i] for i in bg["P"]]
    t, ltrig = bg["t"], bg["ltrig"]
    inT = t >= 1e3
    # (a) 確かめ: 背景に入っていて、種から育ったが小さいままの準位(l = m <= SR_EXACT_M と、それ以外で育ったもの)
    val = []
    Lact_all = np.log(np.maximum(bg["u"], bg["uq"]) / bg["uq"])
    for i, k in enumerate(modes):
        La = Lact_all[i]
        if La.max() < 5.0 or k in P[:1]:
            continue
        others = [j for j in P if j != k]
        Lp, info = level_L(bg, k, others)
        if (Lp - ltrig)[inT].max() > 0:                            # 頭打ちの項を入れて解き直す
            Lp, info = level_L(bg, k, others, with_quench=True)
        lin = inT & (La <= ltrig)                                  # 線形の扱いが使える年齢(実際の占有が小さい)
        if lin.sum() < 2:
            continue
        j = int(np.flatnonzero(lin)[np.argmax(np.abs(Lp - La)[lin])])
        jm = int(np.flatnonzero(lin)[np.argmax(La[lin])])
        val.append(dict(level=label(k), L_actual_max_linear=float(La[jm]), L_pred_there=float(Lp[jm]), max_abs_dL=float(np.abs(Lp - La)[lin].max()), t_at_max_dL=float(t[j]),
                        L_actual_at=float(La[j]), L_pred_at=float(Lp[j]), exact_sr=info["sr_factor"] is not None, gain=info["gain"], gw=info["gw"], sr=info["sr"], quench=info["quench"]))
    # (b) 除いた準位
    cands = [(n, l, m) for n in range(9, N_FULL + 1) for l in range(1, n) for m in range(1, l + 1)]
    cands += [(n, m, m) for n in LADDER_N for m in range(1, SR_EXACT_M + 1)]
    cands = [k for k in cands if k not in modes]
    exc = []
    for k in cands:
        Lp, info = level_L(bg, k, P, with_loss=False)
        if (ltrig - Lp)[inT].min() <= LOSS_WITHIN:               # 育つ所に近い準位だけ、減る過程も入れて解き直す
            Lp, info = level_L(bg, k, P, with_loss=True)
            if (ltrig - Lp)[inT].min() <= 0:                       # それでも育つなら、頭打ちの項も入れる
                Lp, info = level_L(bg, k, P, with_loss=True, with_quench=True)
        marg = ltrig - Lp
        j = int(np.flatnonzero(inT)[np.argmin(marg[inT])])
        hit = np.flatnonzero(inT & (marg <= 0))
        exc.append(dict(level=label(k), n=k[0], l=k[1], m=k[2], L_max=float(Lp[inT].max()), margin=float(marg[j]), t_closest=float(t[j]),
                        t_grow=float(t[hit[0]]) if len(hit) else None, **info))
    # 背景で実際にいちばん育った準位(l = m の列ごと)
    lad = {}
    for m in range(1, SR_EXACT_M + 1):
        inlad = [(k, float(Lact_all[i].max())) for i, k in enumerate(modes) if k[1] == k[2] == m]
        ex = [(e["level"], e["L_max"]) for e in exc if e["l"] == e["m"] == m]
        lad[str(m)] = dict(included=[(label(k), v) for k, v in inlad], excluded=ex)
    out = dict(pid=pid, group=pt["group"], piece=pt["piece"], alpha=pt["alpha"], log10_f=float(np.log10(pt["f"])), M=pt["M"],
               in_region=bool(pt["alpha"] >= E35.R.REGION_A_MIN and pt["f"] >= 10.0 ** E35.R.REGION_LF_MIN), background=[label(k) for k in P],
               ref_states=ref_states(bg)[0], validation=val, excluded=sorted(exc, key=lambda e: e["margin"])[:40], n_excluded=len(exc),
               grows=[e["level"] for e in exc if e["margin"] <= 0], near=[e["level"] for e in exc if 0 < e["margin"] <= NEAR], ladders=lad)
    out["background_run"], out["kerr_dir"] = name, kerr_dir
    os.makedirs(work or WORK, exist_ok=True)
    json.dump(out, open(os.path.join(work or WORK, "pid%d.json" % pid), "w"), indent=1, default=float)
    return pid, dict(_KNEW), dict(_FNEW), len(val), max([v["max_abs_dL"] for v in val] or [0.0]), out["grows"], out["near"]


def _work(name, kerr_dir):
    return WORK if (name == "N8" and kerr_dir is None) else os.path.join(OUT, "work", "e39_" + name)


def _one(args):
    return one_point(*args)


def part_scan(nproc=4, only=None, name="N8", kerr_dir=None):
    from multiprocessing import Pool
    work = _work(name, kerr_dir)
    pids = [p["pid"] for p in E35.points() if (only is None or p["pid"] in only) and not os.path.exists(os.path.join(work, "pid%d.json" % p["pid"]))]
    print(len(pids), "points to do,", nproc, "at a time, background", name, "tables", kerr_dir, flush=True)
    K, F = _load(KCACHE), _load(FCACHE)
    with Pool(nproc, maxtasksperchild=1) as pool:
        for pid, knew, fnew, nval, dl, grows, near in pool.imap_unordered(_one, [(pid, name, kerr_dir, work) for pid in pids]):
            K.update(knew)
            F.update(fnew)
            json.dump(K, open(KCACHE, "w"))
            json.dump(F, open(FCACHE, "w"))
            print("pid %-9d validated levels %2d max |dL| %6.2f | grows: %s | near: %s" % (pid, nval, dl, ",".join(grows) or "-", ",".join(near[:8]) or "-"), flush=True)
    part_summary(None if work == WORK else name)


# ---------- 個別の確かめ ----------
def part_point(pid, name="N8", kerr_dir=None):
    """一つの点だけを調べる(背景の解の名前と、Teukolsky の表の場所を選べる)。結果は out/work/e39_<名前>/pid<番号>.json(名前が N8 なら out/work/e39)。"""
    work = _work(name, kerr_dir)
    r = one_point(pid, name=name, kerr_dir=kerr_dir, work=work)
    K, F = _load(KCACHE), _load(FCACHE)
    K.update(r[1]); F.update(r[2])
    json.dump(K, open(KCACHE, "w")); json.dump(F, open(FCACHE, "w"))
    d = json.load(open(os.path.join(work, "pid%d.json" % pid)))
    print("pid", pid, "background", d["background"], "grows", d["grows"][:8], "near", d["near"][:8])
    for v in d["validation"]:
        print("  %-9s actual %7.1f predicted %7.1f | max |dL| %7.1f at %.2e yr" % (v["level"], v["L_actual_max_linear"], v["L_pred_there"], v["max_abs_dL"], v["t_at_max_dL"]))


def part_curve(pid, levels):
    """背景に入っている準位について、見積もり(頭打ちの項つき)と実際の L(t) を並べる。自己相互作用で作られる準位の、育ち始める年齢と頭打ちの高さを比べる。"""
    _K.update(_load(KCACHE)); _F.update(_load(FCACHE))
    pt = [p for p in E35.points() if p["pid"] == pid][0]
    bg = background(pt)
    modes, P, t = bg["modes"], [bg["modes"][i] for i in bg["P"]], bg["t"]
    out = dict(pid=pid, alpha=pt["alpha"], log10_f=float(np.log10(pt["f"])), background=[label(k) for k in P], levels=[])
    first = lambda L, x: float(t[np.flatnonzero(L >= x)[0]]) if (L >= x).any() else None      # noqa: E731
    for k in levels:
        Lq, info = level_L(bg, k, [j for j in P if j != k], with_quench=True)
        ua = bg["u"][modes.index(k)]
        La = np.log(np.maximum(ua, bg["uq"]) / bg["uq"])
        row = dict(level=label(k), quench=info["quench"], t_L80_pred=first(Lq, 80.0), t_L80_actual=first(La, 80.0), L_end_pred=float(Lq[-1]), L_end_actual=float(La[-1]),
                   u_end_pred=float(bg["uq"] * np.exp(min(Lq[-1], 700.0))), u_end_actual=float(ua[-1]), L_max_pred=float(Lq.max()), L_max_actual=float(La.max()),
                   u_dom_end=float(bg["udom"][-1]))
        row["u_end_ratio_pred_over_actual"] = row["u_end_pred"] / row["u_end_actual"]
        out["levels"].append(row)
        print(row)
    d = _load(os.path.join(OUT, "e39.json"))
    d.setdefault("curves", {})[str(pid)] = out
    json.dump(d, open(os.path.join(OUT, "e39.json"), "w"), indent=1, default=float)


def part_massnorm(pid=176, m=3):
    """占有の規格化 (M0/M)^(2(p-1)) を入れたときと入れないときで、l = m の列の準位の L を、列の準位が初めて 1e-6 を越える直前の年齢で比べる
    (公開コードの実際の解とも)。"""
    global MASSNORM
    _K.update(_load(KCACHE)); _F.update(_load(FCACHE))
    pt = [p for p in E35.points() if p["pid"] == pid][0]
    res = {}
    for flag in (True, False):
        MASSNORM = flag
        bg = background(pt)
        modes, P, t = bg["modes"], [bg["modes"][i] for i in bg["P"]], bg["t"]
        lad = [k for k in modes if k[1] == k[2] == m]
        tt = min([t[np.flatnonzero(bg["u"][modes.index(k)] > 1e-6)[0]] for k in lad if (bg["u"][modes.index(k)] > 1e-6).any()])
        i = int(np.searchsorted(t, tt)) - 1
        rows = []
        for k in lad + [(n, m, m) for n in (9, 10)]:
            L, _ = level_L(bg, k, [j for j in P if j != k])
            act = float(np.log(max(bg["u"][modes.index(k)][i], bg["uq"]) / bg["uq"])) if k in modes else None
            rows.append(dict(level=label(k), L_pred=float(L[i]), L_actual=act))
        res["with" if flag else "without"] = dict(t_yr=float(t[i]), mass_factor=float(bg["mr"][i]), rows=rows)
    MASSNORM = True
    bgm = background(pt)
    res["M0_over_M_squared"] = float(((bgm["alpha"][0] / bgm["alpha"]) ** 2)[int(np.searchsorted(bgm["t"], res["with"]["t_yr"]))])
    d = _load(os.path.join(OUT, "e39.json"))
    d["massnorm"] = dict(pid=pid, m=m, **res)
    json.dump(d, open(os.path.join(OUT, "e39.json"), "w"), indent=1, default=float)
    for a_, b_ in zip(res["with"]["rows"], res["without"]["rows"]):
        print("%-8s actual %s | with factor %.1f | without %.1f" % (a_["level"], "%.1f" % a_["L_actual"] if a_["L_actual"] is not None else "-", a_["L_pred"], b_["L_pred"]))


def part_summary(tag=None):
    """点ごとの結果を集める。tag(背景の名前。例: N8kerr)を渡すと、out/work/e39_<tag> の結果だけを集めて out/e39_<tag>.json に書く。
    渡さなければ、平らな時空の式の結果(下の二つの場所)を集めて out/e39.json に書く。out/work/e39(今の版)にない点は、out/work/e39_nonrel_v1(頭打ちの項 q と、上の準位からの遷移による増加を入れる前の版。
    重力波と超放射で決まる準位の値は今の版と同じ式)から読み、version に印を残す。"""
    rows, seen = [], set()
    outpath = os.path.join(OUT, "e39.json" if tag is None else "e39_%s.json" % tag)
    places = (("current", WORK), ("v1", os.path.join(OUT, "work", "e39_nonrel_v1"))) if tag is None else (("current", os.path.join(OUT, "work", "e39_" + tag)),)
    for ver, dd in places:
        for f in sorted(glob.glob(os.path.join(dd, "pid*.json"))):
            r = json.load(open(f))
            if r["pid"] not in seen:
                seen.add(r["pid"]); r["version"] = ver; rows.append(r)
    val = [dict(v, pid=r["pid"], version=r["version"], gw_sr_only=bool(v["gain"] < 1.0)) for r in rows for v in r["validation"]]
    dl = np.array([v["max_abs_dL"] for v in val])
    ex = np.array([v["exact_sr"] for v in val])
    gs = np.array([v["gw_sr_only"] for v in val])                  # 自己相互作用で作られる分がほとんどない準位(重力波と超放射で決まる)
    big = np.array([v["L_actual_max_linear"] >= 20.0 for v in val])

    def vs(m):
        x = dl[m]
        return dict(n=int(len(x)), within_1=int((x <= 1).sum()), within_5=int((x <= 5).sum()), within_20=int((x <= 20).sum()), median=float(np.median(x)) if len(x) else None,
                    max=float(x.max()) if len(x) else None)
    # 山の高さ: 実際の占有が(線形の範囲で)いちばん大きい年齢での、見積もりと実際の L の差。「育つ所に届くか」を決めるのはこの高さである。
    pk = np.array([abs(v["L_pred_there"] - v["L_actual_max_linear"]) for v in val])
    srdrv = np.array([v["sr"] > v["gain"] for v in val])            # 超放射で育つ準位(自己相互作用で作られる分より、超放射の分が大きい)

    def ps(m):
        x = pk[m]
        return dict(n=int(len(x)), within_0p5=int((x <= 0.5).sum()), within_2=int((x <= 2).sum()), within_10=int((x <= 10).sum()), median=float(np.median(x)) if len(x) else None,
                    max=float(x.max()) if len(x) else None)
    peak = dict(sr_driven=ps(srdrv & big), si_fed=ps(~srdrv & big),
                sr_driven_levels=sorted({v["level"] for v, a, b in zip(val, srdrv, big) if a and b}), si_fed_levels=sorted({v["level"] for v, a, b in zip(val, srdrv, big) if b and not a}),
                si_fed_rows=[dict(pid=v["pid"], level=v["level"], L_actual=v["L_actual_max_linear"], L_pred=v["L_pred_there"]) for v, a, b in zip(val, srdrv, big) if b and not a],
                sr_driven_worst=sorted([dict(pid=v["pid"], level=v["level"], L_actual=v["L_actual_max_linear"], L_pred=v["L_pred_there"]) for v, a, b in zip(val, srdrv, big) if a and b],
                                       key=lambda q: -abs(q["L_pred"] - q["L_actual"]))[:6])
    rel = []
    for f in (sorted(glob.glob(os.path.join(OUT, "work", "e39_N8rel", "pid*.json"))) if tag is None else []):
        r = json.load(open(f))
        rel.append(dict(pid=r["pid"], alpha=r["alpha"], log10_f=r["log10_f"], background=r["background"], kerr_dir=os.path.basename(str(r.get("kerr_dir")).rstrip("/")),
                        validation=[dict(level=v["level"], L_actual=v["L_actual_max_linear"], L_pred=v["L_pred_there"], max_abs_dL=v["max_abs_dL"]) for v in r["validation"]],
                        grows=r["grows"], near=r["near"]))
    out = dict(points=len(rows), GROW=GROW, NEAR=NEAR,
               validation=dict(levels=len(val), all=vs(np.ones(len(dl), bool)), exact_sr=vs(ex), leading_sr=vs(~ex), gw_sr_levels_grown=vs(gs & big), si_fed_levels_grown=vs(~gs & big),
                               worst=sorted(val, key=lambda v: -v["max_abs_dL"])[:12], peak=peak),
               rel_test=rel,
               with_growing=int(sum(bool(r["grows"]) for r in rows)), with_near=int(sum(bool(r["near"]) and not r["grows"] for r in rows)),
               in_region=dict(points=int(sum(r["in_region"] for r in rows)), with_growing=int(sum(r["in_region"] and bool(r["grows"]) for r in rows)),
                              with_near=int(sum(r["in_region"] and bool(r["near"]) and not r["grows"] for r in rows))),
               outside_region=dict(points=int(sum(not r["in_region"] for r in rows)), with_growing=int(sum((not r["in_region"]) and bool(r["grows"]) for r in rows)),
                                   with_near=int(sum((not r["in_region"]) and bool(r["near"]) and not r["grows"] for r in rows))),
               rows=[dict(pid=r["pid"], group=r["group"], piece=r["piece"], alpha=r["alpha"], log10_f=r["log10_f"], M=r["M"], in_region=r["in_region"], background=r["background"],
                          grows=r["grows"], near=r["near"], closest=r["excluded"][:3], ladders=r["ladders"],
                          validation_max_dL=max([v["max_abs_dL"] for v in r["validation"]] or [0.0]), validated=len(r["validation"])) for r in rows])
    prev = _load(outpath)
    for k in ("curves", "massnorm"):
        if k in prev:
            out[k] = prev[k]
    for r_, rr in zip(out["rows"], rows):
        r_["version"] = rr["version"]
    out["background_run"], out["kerr_tables"] = ("N8" if tag is None else tag), (None if tag is None else sorted({os.path.basename(str(r.get("kerr_dir")).rstrip("/")) for r in rows}))
    json.dump(out, open(outpath, "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in out.items() if k not in ("rows", "curves", "massnorm")}, indent=1)[:3000])


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    if part == "scan":
        part_scan(int(sys.argv[2]) if len(sys.argv) > 2 else 4, {int(x) for x in sys.argv[3].split(",")} if len(sys.argv) > 3 and sys.argv[3] != "all" else None,
                  sys.argv[4] if len(sys.argv) > 4 else "N8", sys.argv[5] if len(sys.argv) > 5 else None)
    elif part == "summary":
        part_summary(sys.argv[2] if len(sys.argv) > 2 else None)
    elif part == "point":
        part_point(int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "N8", sys.argv[4] if len(sys.argv) > 4 else None)
    elif part == "curve":
        part_curve(int(sys.argv[2]), [tuple(int(x) for x in a.split("-")) for a in sys.argv[3:]])
    elif part == "massnorm":
        part_massnorm(int(sys.argv[2]) if len(sys.argv) > 2 else 176)
    else:
        raise SystemExit(__doc__)
