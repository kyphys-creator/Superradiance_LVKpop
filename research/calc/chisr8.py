"""chi_SR の 8 準位版(D18 の新しい値の表 out/reftab8.npz、研究ノート E24・E25)。プロジェクト版。

単体版 share/chi_sr8/chi_sr8.py と同じ規則を、プロジェクトの部品(reftab8 の core8・_corner_b、reftab の印の定数)で書いたもの。
値の引き方そのものは reftab8.lookup8 と同じである(E25 で基準の曲線と照合した引き方)。二つの版が値も印も一致することは
calc/export_chisr8.py が確かめる。設計はユーザーに示した案(2026-11-29、「この案で作る」)。

表は、単体版に入れる詰めた形(pack)で持つ: log10 tau は uint16 の符号(刻み 2.7e-4 dex。reftab.quantize_lt)、戻り RZ は float16、
alpha の節は区分ごとに解いた節のある範囲だけ。

    chi, regime = chi_sr8(tab, M, chi0, T_yr, mu_eV, f_gev)
    chi, regime, lo, hi = chi_sr8(tab, M, chi0, T_yr, mu_eV, f_gev, with_bounds=True)

regime(印。番号は E21 の版に合わせた。2 と 4 は使わない):
  0 = 何も起きない。chi0 を返す: chi0 が 544 の臨界以下、区分 -1・-2 で alpha が節のいちばん下より小さい(雲が表の範囲のうちに
      育たない)、alpha < 0.008 で 211 の雲が年齢のうちに育たない
  1 = 表の値
  3 = 値を返さない(予言ではない)。chi には上の端(有効な最後の年齢の値。なければ chi0)を入れる: 重みのある角の節が
      その年齢まで解けていない(E25 の二つの範囲)、alpha > 0.5、chi0 > 0.995、alpha < 0.008 で 211 の雲が育ちうる、
      M が 1--300 Msun の外、mu T > 0.13 eV yr、初期スピンの位置が節の外(臨界のすぐ上か下、段の幅の 0.1%)
  5 = 値は表の補間だが、節のあいだで補間できない所(E18・E19 の規則を、定数もそのまま移した)
両端 (lo, hi): 印 0・1 は値そのもの。印 3 は lo = min(chi0, 0.85 x 544 の臨界)(alpha が表の外なら 0)、hi = 上の端。
0.85 は、BH の質量が減る分だけ表の節が 544 の臨界より下まで降りるため(いちばん低い節で 0.88 倍)。
印 5 は角の節の値の最小と最大(目安)。
f は表の範囲(1e8--10^20.5 GeV)に止める(上の二つの節は値が同じ。下の節では、表の範囲のうちにスピンがほぼ動かない)。
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reftab as R  # noqa: E402
import reftab8 as R8  # noqa: E402
import sr  # noqa: E402

THETA_V, THETA_K = 0.06, 0.05          # 印 5(速い段差)の閾値。E18 の lookup_rt3 の既定
MARGIN = 10.0                          # 表を引くのは、節が解けた範囲の 1/10 まで(lookup8 の既定)
E_MARGIN = 20.0                        # alpha < 0.008: 211 の占有数が N0 M^2 e^-20 個に届かなければ、何も起きないとする
CRIT_LO = 0.003                        # 臨界の表の下端
LOW_FRAC = 0.85                        # 印 3 の下の端 = 544 の臨界スピンのこの倍(BH の質量が減る分だけ、表の節は 544 の臨界より下まで降りる。いちばん低い節で 0.88 倍)
PIECE_TAG = {1: "p1", 0: "p0", -1: "m1", -2: "m2"}
A_LO, A_HI = float(R8.A_NODES[0]), float(R8.A_NODES[-1])


# ---------- 詰めた表 ----------
def pack(tab_path, lf_min=None, early5=None):
    """束ねた表(reftab8.npz)を、単体版に入れる配列の辞書にする。
    表に未確定の印 und_<区分> があれば入れる(その節に重みがかかる点は印 5。E85)。lf_min を渡すと LF_MIN に入れる
    (log10 f がそれより小さい点は表を引かず、印 3。D24)。early5 = (THETA_V2, THETA_K2, CLIFF_DT, THETA_C) を渡すと、
    印 5 を早く始める規則の定数として入れる(_flags。E85)。どれも無ければ、これまでと同じ配列だけを返す。"""
    z = np.load(tab_path)
    crit = np.load(R8.CRIT_PATH)
    out = {}
    for p, tg in PIECE_TAG.items():
        st = z[f"status_{tg}"]
        ia = np.flatnonzero((st >= 0).any(axis=(1, 2, 3)))
        assert np.all(np.diff(ia) == 1), "解いた alpha の節が続いていない"
        a0, a1 = int(ia[0]), int(ia[-1]) + 1
        assert (st[a0:a1] >= 0).all() and (st[a0:a1] <= 1).all(), "解いた範囲の中に、解いていない節か失敗の節がある"
        LT = z[f"LT_{tg}"][a0:a1].astype(float)
        fin0 = np.isfinite(LT)
        assert not np.any((LT[fin0] < R.LT_LO) | (LT[fin0] > R.LT_HI)), "log10 tau が符号の範囲の外"
        q = R.quantize_lt(LT).astype(np.int64)
        fin = q != 65535
        nreach = fin.sum(-1)
        K = q.shape[-1]
        assert np.all(fin == (np.arange(K) < nreach[..., None])), "届いた準位が先頭に続いていない"
        c = np.where(fin, q, 0)
        c[..., 0] = 0
        d = np.diff(c, axis=-1, prepend=0)
        d = np.where(np.arange(K) < nreach[..., None], d, 0)
        assert d.min() >= 0 and d.max() < 65536
        out[f"LTd_{tg}"] = d.astype(np.uint16)
        out[f"nreach_{tg}"] = nreach.astype(np.uint16)
        out[f"RZ_{tg}"] = z[f"RZ_{tg}"][a0:a1].astype(np.float16)
        out[f"status_{tg}"] = st[a0:a1].astype(np.int8)
        out[f"tau_valid_{tg}"] = z[f"tau_valid_{tg}"][a0:a1].astype(np.float32)
        out[f"KI_{tg}"] = z[f"KI_{tg}"][a0:a1]
        out[f"KS_{tg}"] = z[f"KS_{tg}"][a0:a1 - 1]
        out[f"A_NODES_{tg}"] = z["A_NODES"][a0:a1].astype(float)
        out[f"S_NODES_{tg}"] = z[f"S_NODES_{tg}"].astype(float)
        if "und_p1" in z.files:
            out[f"und_{tg}"] = z[f"und_{tg}"][a0:a1].astype(bool) if f"und_{tg}" in z.files else np.zeros(st[a0:a1].shape, bool)
    out.update(LF_NODES=z["LF_NODES"].astype(float), M_NODES=z["M_NODES"].astype(float), P8=z["P8"].astype(float),
               G_LT=z["G_LT"].astype(float), TAU_MAX=float(z["TAU_MAX"]), crit_alpha=crit["alpha"].astype(float),
               crit_c=crit["c"].astype(float), LT_LO=R.LT_LO, LT_STEP=R.LT_STEP, CHI_TOP=R8.CHI_TOP, N0=sr.N0,
               TSUN=sr.TSUN, HBAR_EVS=sr.HBAR_EVS, YR=sr.YR, A_LO=A_LO, A_HI=A_HI, THETA_V=THETA_V, THETA_K=THETA_K,
               MARGIN=MARGIN, E_MARGIN=E_MARGIN, LOW_FRAC=LOW_FRAC, KI_BLOCK=R.KI_BLOCK, KI_STEP=R.KI_STEP, KS_STEP=R.KS_STEP, KS_MIN=R.KS_MIN,
               KS_CAP=R.KS_CAP, THETA_SW=R.THETA_SW, THETA_P=R.THETA_P, provenance=str(z["provenance"]))
    if lf_min is not None:
        out["LF_MIN"] = float(lf_min)
    if early5 is not None:
        out["EARLY5"] = np.asarray(early5, float)
    return out


class _LT:
    """log10 tau を uint16 の符号のまま持ち、引いた要素だけを実数に直す。"""
    __slots__ = ("q",)

    def __init__(self, q):
        self.q = q

    @property
    def shape(self):
        return self.q.shape

    def __getitem__(self, idx):
        return R.dequantize_lt(self.q[idx])


def unpack(arrs):
    """詰めた配列(pack の辞書か、保存した npz)を、lookup8 と同じ形の表にする。"""
    tab = {}
    for p, tg in PIECE_TAG.items():
        nr = np.asarray(arrs[f"nreach_{tg}"]).astype(np.int64)
        codes = np.cumsum(arrs[f"LTd_{tg}"], axis=-1, dtype=np.uint16)
        codes[np.arange(codes.shape[-1]) >= nr[..., None]] = 65535
        codes[..., 0] = np.where(nr > 0, 0, 65535)
        tab[p] = dict(LT=_LT(codes), RZ=np.asarray(arrs[f"RZ_{tg}"]), status=np.asarray(arrs[f"status_{tg}"]),
                      tau_valid=np.asarray(arrs[f"tau_valid_{tg}"]), a_nodes=np.asarray(arrs[f"A_NODES_{tg}"]),
                      s_nodes=np.asarray(arrs[f"S_NODES_{tg}"]), lf_nodes=np.asarray(arrs["LF_NODES"]),
                      KI=np.asarray(arrs[f"KI_{tg}"]), KS=np.asarray(arrs[f"KS_{tg}"]),
                      und=np.asarray(arrs[f"und_{tg}"]) if f"und_{tg}" in arrs else None,
                      lf_min=float(arrs["LF_MIN"]) if "LF_MIN" in arrs else None,
                      early5=tuple(float(x) for x in arrs["EARLY5"]) if "EARLY5" in arrs else None)
    return tab


# ---------- 部品 ----------
def g211(a, chi):
    """211 の超放射の率 / mu(占有数の率。1908.10370 の式 2.32。alpha < 0.008 でだけ使う)。"""
    rp = 1.0 + np.sqrt(1.0 - chi ** 2)
    w = a * (1 - a ** 2 / 8.0 - a ** 4 / 128.0 + (-6.0 / 3.0 + 2.0 / 2.0) * a ** 4 / 8.0 + (16.0 / 24.0) * chi * a ** 5 / 8.0)
    g = (1 - chi ** 2) + (chi - 2 * rp * w) ** 2
    return 4.0 * rp * (1.0 / 48.0) * g * (chi / (2 * rp) - w) * a ** 8


def crit1_low(a):
    """211 の臨界スピン(alpha < 0.008 で使う。臨界の表の下端 0.003 より下は解析式)。"""
    z = np.load(R8.CRIT_PATH)
    tab = np.interp(np.log(np.maximum(a, CRIT_LO)), np.log(z["alpha"]), z["c"][:, 0])
    ap = a * (1 - a ** 2 / 8.0)
    return np.where(a >= CRIT_LO, tab, 4 * ap / (1 + 4 * ap ** 2))


def _corner_scan(t, p, tau, a, sig, f, M, csq, lq, Ln):
    """重みのある角の節を回って、有効か、角の節の値の最小・最大、角の節がいる準位の範囲、使える tau の上限を出す。"""
    an, sn, lfn = t["a_nodes"], t["s_nodes"], t["lf_nodes"]
    LT, RZ = t["LT"], t["RZ"]
    ia, ta = R._bracket(np.log(a), np.log(an))
    js, ts = R._bracket(np.log(sig), np.log(sn))
    kf, tf = R._bracket(np.clip(np.log10(f), lfn[0], lfn[-1]), lfn)
    il, tl = R._bracket(R.L_of_M(M), Ln)
    n = len(a)
    ok = np.ones(n, bool)
    lim = np.full(n, R8.TAU_MAX / MARGIN)
    vmin = np.full(n, np.inf)
    vmax = np.full(n, -np.inf)
    kmin = np.full(n, 10 ** 9)
    kmax = np.zeros(n, int)
    und = np.zeros(n, bool)                # 重みのある角の節に、未確定の印の節がある(E85)
    corners = []
    for da in (0, 1):
        for ds in (0, 1):
            for df in (0, 1):
                wc = (ta if da else 1 - ta) * (ts if ds else 1 - ts) * (tf if df else 1 - tf)
                a_, s_, f_ = ia + da, js + ds, kf + df
                pos = wc > 0
                for il_, wl in ((il, 1 - tl), (il + 1, tl)):
                    st, tv = t["status"][a_, s_, f_, il_], t["tau_valid"][a_, s_, f_, il_]
                    good = (st == 0) | ((st == 1) & (tv >= MARGIN * tau))
                    ok &= ~((wc * wl > 0) & ~good)
                    node = np.where(st == 0, np.inf, np.where(st == 1, tv.astype(float) / MARGIN, 0.0))
                    lim = np.where(wc * wl > 0, np.minimum(lim, node), lim)
                    if t.get("und") is not None:
                        und |= (wc * wl > 0) & t["und"][a_, s_, f_, il_]
                bc, kc = R8._corner_b(LT, RZ, a_, s_, f_, il, tl, lq)
                xc = np.asarray(R8.chi_of_w(R8.w_of_b(bc, p, sig), csq), float)
                vmin = np.where(pos, np.minimum(vmin, xc), vmin)
                vmax = np.where(pos, np.maximum(vmax, xc), vmax)
                kmin = np.where(pos, np.minimum(kmin, kc), kmin)
                kmax = np.where(pos, np.maximum(kmax, kc), kmax)
                corners.append((a_, s_, f_, pos))
    return dict(ia=ia, js=js, kf=kf, il=il, ts=ts, tf=tf, ok=ok, lim=lim, vmin=vmin, vmax=vmax, kmin=kmin, kmax=kmax, corners=corners, und=und)


def _flags(t, p, sc, c, blocked, T, a, sig, f, M, mu, csq, Ln):
    """印 5 の規則(E18 の sharp と、E19 の kink)。"""
    an, sn, lfn = t["a_nodes"], t["s_nodes"], t["lf_nodes"]
    LT, RZ, KI, KS = t["LT"], t["RZ"], t["KI"], t["KS"]
    n = len(a)
    il = sc["il"]
    b0 = np.clip(sc["kmin"] // R.KI_BLOCK, 0, KI.shape[-1] - 1)
    b1 = np.clip((sc["kmax"] + 1) // R.KI_BLOCK, 0, KI.shape[-1] - 1)
    nblk = int(np.max(b1 - b0)) + 1 if n else 0
    kmaxv = np.zeros(n)
    for (a_, s_, f_, pos) in sc["corners"]:
        for il_ in (il, il + 1):
            for d in range(nblk):
                bb = np.minimum(b0 + d, b1)
                kmaxv = np.where(pos, np.maximum(kmaxv, KI[a_, s_, f_, il_, bb] * R.KI_STEP), kmaxv)
    dq = np.zeros(n)
    for ds in (0, 1):
        for df in (0, 1):
            pos = ((sc["ts"] if ds else 1 - sc["ts"]) * (sc["tf"] if df else 1 - sc["tf"])) > 0
            for il_ in (il, il + 1):
                for d in range(nblk):
                    bb = np.minimum(b0 + d, b1)
                    dq = np.where(pos, np.maximum(dq, KS[sc["ia"], sc["js"] + ds, sc["kf"] + df, il_, bb] * R.KS_STEP), dq)
    kq = np.zeros(n, bool)
    mk = np.flatnonzero(dq > R.KS_MIN)
    if len(mk):
        sh = 10.0 ** np.minimum(dq[mk], R.KS_CAP)
        dv = np.zeros(len(mk))
        csm = tuple(x[mk] for x in csq)
        for Ts in (T[mk] * sh, T[mk] / sh):
            cs_, _, _ = R8.core8(Ts, a[mk], sig[mk], p, f[mk], M[mk], mu[mk], csm, LT, RZ, an, sn, lfn, Ln)
            dv = np.fmax(dv, np.abs(cs_ - c[mk]))
        kq[mk] = ~(dv <= R.THETA_SW)
    spread = sc["vmax"] - sc["vmin"]
    sharp = (spread > THETA_V) & (kmaxv > THETA_K)
    kink = kq | (blocked & (spread > R.THETA_P))
    if t.get("early5") is not None:
        # 印 5 を早く始める(E85。節のあいだを直接解いた点との照合で、印 5 の始まる手前に 0.03 を越える年齢があった)。
        # (1) 段差の時刻の曲がりが大きい所(THETA_K2 [dex] 以上)では、角の節の値の幅が THETA_V2 を越えたら印 5。
        # (2) 崖: 時刻を exp(±CLIFF_DT) 倍ずらすと値が THETA_C より変わる年齢は印 5(時刻のわずかな誤差が値の大きな誤差になる)。
        v2, k2, dt, thc = t["early5"]
        sharp = sharp | ((spread > v2) & (kmaxv > k2))
        g = np.zeros(n)
        for Ts in (T * np.exp(dt), T * np.exp(-dt)):
            cs_, _, _ = R8.core8(Ts, a, sig, p, f, M, mu, csq, LT, RZ, an, sn, lfn, Ln)
            g = np.fmax(g, np.abs(cs_ - c))
        kink = kink | (g > thc)
    return sharp | kink


def _check(M, chi0, T_yr, mu_eV, f_gev):
    for name, x in (("M", M), ("chi0", chi0), ("T_yr", T_yr), ("mu_eV", mu_eV), ("f_GeV", f_gev)):
        if not np.all(np.isfinite(x)):
            raise ValueError(f"{name} に有限でない値がある")
    if np.any((chi0 < 0) | (chi0 >= 1)):
        raise ValueError("chi0 は 0 <= chi0 < 1")
    if np.any(M <= 0) or np.any(mu_eV <= 0) or np.any(f_gev <= 0) or np.any(T_yr < 0):
        raise ValueError("M, mu_eV, f_GeV は正、T_yr は 0 以上")


def chi_sr8(tab, M, chi0, T_yr, mu_eV, f_gev, with_bounds=False):
    M, chi0, T_yr, mu_eV, f_gev = np.broadcast_arrays(*[np.asarray(x, float) for x in (M, chi0, T_yr, mu_eV, f_gev)])
    shape = M.shape
    M, chi0, T, mu, f = (x.ravel().copy() for x in (M, chi0, T_yr, mu_eV, f_gev))
    _check(M, chi0, T, mu, f)
    n = len(M)
    a = sr.alpha_of(M, mu)
    tau = mu * T
    lfn = tab[1]["lf_nodes"]
    fc = np.clip(f, 10.0 ** lfn[0], 10.0 ** lfn[-1])
    Ln = R.L_of_M(R8.M_NODES)
    chi = chi0.copy()
    reg = np.full(n, 3)
    lo = np.zeros(n)                       # 表の alpha の範囲の外では、下の端は 0(何も言えない)
    hi = chi0.copy()
    # alpha < 0.008: 211 の雲が年齢のうちに育たなければ、何も起きない
    i = np.flatnonzero(a < A_LO)
    if len(i):
        nosr = chi0[i] <= crit1_low(a[i])
        efold = g211(a[i], np.minimum(chi0[i], R8.CHI_TOP)) * (mu[i] / sr.HBAR_EVS) * (T[i] * sr.YR)
        quiet = nosr | (efold < R.L_of_M(M[i]) - E_MARGIN)
        reg[i[quiet]] = 0
        lo[i[quiet]] = chi0[i[quiet]]
    # 表の alpha の範囲
    mid = np.flatnonzero((a >= A_LO) & (a <= A_HI))
    if len(mid):
        cs = R8.crit(a[mid])
        w0 = np.asarray(R8.w_of_chi(chi0[mid], cs), float)
        lo[mid] = np.minimum(chi0[mid], LOW_FRAC * cs[3])
        top = chi0[mid] > R8.CHI_TOP
        below = ~top & (w0 <= -2)
        reg[mid[below]] = 0
        lo[mid[below]] = chi0[mid[below]]
        pp = np.where(top | below, -9, np.ceil(w0) - 1).astype(int)
        sg = w0 - pp
        for p, t in tab.items():
            sel = np.flatnonzero(pp == p)
            if len(sel) == 0:
                continue
            an, sn = t["a_nodes"], t["s_nodes"]
            q = mid[sel]
            nonode = a[q] < an[0]                    # 節のいちばん下より小さい alpha: 雲が表の範囲のうちに育たない
            reg[q[nonode]] = 0
            lo[q[nonode]] = chi0[q[nonode]]
            ins = ~nonode & (a[q] <= an[-1]) & (sg[sel] >= sn[0]) & (sg[sel] <= sn[-1]) & (M[q] >= R8.M_NODES[0]) & (M[q] <= R8.M_NODES[-1])
            if t.get("lf_min") is not None:          # 表から外した f の範囲(D24): 表を引かない(印 3 のまま)
                ins &= f[q] >= 10.0 ** t["lf_min"]
            k = np.flatnonzero(ins)
            if len(k) == 0:
                continue
            qq, sig = q[k], sg[sel][k]
            csq = tuple(x[sel][k] for x in cs)
            lq = np.log10(np.maximum(tau[qq], 1e-300))
            sc = _corner_scan(t, p, tau[qq], a[qq], sig, fc[qq], M[qq], csq, lq, Ln)
            c, blk, _ = R8.core8(T[qq], a[qq], sig, p, fc[qq], M[qq], mu[qq], csq, t["LT"], t["RZ"], an, sn, t["lf_nodes"], Ln)
            valid = sc["ok"] & (tau[qq] <= R8.TAU_MAX / MARGIN) & np.isfinite(c)
            v = np.flatnonzero(valid)
            if len(v):
                # 印は内側の点の全部で出し、有効な点でだけ使う(有効でない点の値は使わない)
                f5 = (_flags(t, p, sc, c, blk, T[qq], a[qq], sig, fc[qq], M[qq], mu[qq], csq, Ln) | sc["und"])[v]
                cv = np.minimum(c[v], chi0[qq[v]])       # 丸めで chi0 を 1e-16 越えることがあるので止める
                chi[qq[v]] = cv
                reg[qq[v]] = np.where(f5, 5, 1)
                lo[qq[v]] = np.where(f5, np.minimum(sc["vmin"][v], cv), cv)
                hi[qq[v]] = np.where(f5, np.minimum(np.maximum(sc["vmax"][v], cv), chi0[qq[v]]), cv)
            # 有効でない点: 上の端 = 有効な最後の年齢の値
            u = np.flatnonzero(~valid & (sc["lim"] > 0))
            if len(u):
                Tl = sc["lim"][u] / mu[qq[u]] * (1.0 - 1e-6)
                cu, _, _ = R8.core8(Tl, a[qq[u]], sig[u], p, fc[qq[u]], M[qq[u]], mu[qq[u]], tuple(x[u] for x in csq),
                                    t["LT"], t["RZ"], an, sn, t["lf_nodes"], Ln)
                good = np.isfinite(cu)
                cu = np.minimum(cu, chi0[qq[u]])
                chi[qq[u[good]]] = cu[good]
                hi[qq[u[good]]] = cu[good]
                lo[qq[u[good]]] = np.minimum(lo[qq[u[good]]], cu[good])
    out = (chi.reshape(shape), reg.reshape(shape))
    return out + (lo.reshape(shape), hi.reshape(shape)) if with_bounds else out
