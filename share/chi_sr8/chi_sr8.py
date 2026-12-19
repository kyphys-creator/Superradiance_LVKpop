"""chi_SR(8 準位版): 自己相互作用のある ALP の超放射で、年齢 T のあとの BH のスピン(単体版、numpy だけ)。

使い方(share/chi_sr の E21 の版と同じ呼び方):
    from chi_sr8 import ChiSR8
    model = ChiSR8("chi_sr8_tables.npz")
    chi_T, regime = model(M_msun, chi0, T_yr, mu_eV, f_GeV)          # どれも配列でよい(ブロードキャスト)
    lo, hi, regime = model.bounds(M_msun, chi0, T_yr, mu_eV, f_GeV)  # 両端(印 3・5 の標本を挟むのに使う)
入力は有限の値で、0 <= chi0 < 1、M_msun > 0、mu_eV > 0、T_yr >= 0、f_GeV > 0。外れると ValueError。

値は、公開されている運動論のコード(113 準位: n <= 8 の 106 準位と 911--977。重力波の率は Kerr の表)で節ごとに解いた表を引く。
表の f の範囲は 10^11.25--10^20.5 GeV。それより小さい f は表を引かず、印 3 を返す。

regime(印。番号は E21 の版に合わせた。2 と 4 は使わない):
    0 = 何も起きない。chi0 を返す: chi0 が 544 の臨界スピン以下。433・544 から育つ BH で、alpha が表の節のいちばん下
        (433: 0.083、544: 0.186)より小さい(雲が表の範囲のうちに育たない)。alpha < 0.008 で 211 の雲が年齢のうちに育たない
    1 = 表の値
    3 = 値を返さない(予言ではない)。chi_T には「上の端」(表が有効な最後の年齢の値。なければ chi0)を入れる:
        重みのある角の節がその年齢まで解けていない(README の「使えない範囲」)、alpha > 0.5、chi0 > 0.995、
        alpha < 0.008 で 211 の雲が育ちうる、M が 1--300 Msun の外、mu T > 0.13 eV yr、
        初期スピンが臨界スピンのすぐ上か下(段の幅の 0.1% 以内)
    5 = 値は表の補間だが、信用できない所(使わない): 表の節のあいだで補間できない所、解き方どうしが合わず値を決められなかった節に
        かかる所、段差の時刻が節のあいだで大きく曲がる所、スピンが急に落ちる段のまっただ中
bounds の両端: 印 0・1 は値そのもの。印 3 は lo = min(chi0, 0.85 x 544 の臨界スピン)(alpha が表の外なら 0)、hi = 上の端。
0.85 倍にするのは、BH の質量が減る分だけ、スピンが 544 の臨界スピンより少し下まで降りうるため(表でいちばん低い節は 0.88 倍)。
印 5 は角の節の値の最小と最大(目安で、厳密な上下限ではない)。
f が 10^20.5 GeV より大きければ、10^20.5 GeV の値を返す(自由場)。

状態: 候補(2026-12-19)。節でない 480 点を同じコードで直接解いて照合した(解けたのは 424 点)。くわしくは README.md。
"""
import os

import numpy as np

__all__ = ["ChiSR8"]

_PIECES = ((1, "p1"), (0, "p0"), (-1, "m1"), (-2, "m2"))
_CONSTS = ("TAU_MAX", "LT_LO", "LT_STEP", "CHI_TOP", "N0", "TSUN", "HBAR_EVS", "YR", "A_LO", "A_HI", "THETA_V", "THETA_K", "MARGIN",
           "E_MARGIN", "LOW_FRAC", "KI_STEP", "KS_STEP", "KS_MIN", "KS_CAP", "THETA_SW", "THETA_P")
_CRIT_LO = 0.003


class _LT:
    """log10 tau の表を uint16 の符号のまま持ち、引いた要素だけを実数に直す(実数で持つより 4 倍小さい)。"""
    __slots__ = ("q", "lo", "step")

    def __init__(self, q, lo, step):
        self.q, self.lo, self.step = q, lo, step

    @property
    def shape(self):
        return self.q.shape

    def __getitem__(self, idx):
        q = np.asarray(self.q[idx])
        v = self.lo + (q.astype(float) - 1) * self.step
        v[q == 0] = -np.inf
        v[q == 65535] = np.nan
        return v


def _bracket(x, nodes):
    """格子 nodes(昇順)で x を挟む添字 i と重み t(x = (1-t) nodes[i] + t nodes[i+1])。端の外は端に止める。"""
    x = np.clip(x, nodes[0], nodes[-1])
    i = np.clip(np.searchsorted(nodes, x, side="right") - 1, 0, len(nodes) - 2)
    t = (x - nodes[i]) / (nodes[i + 1] - nodes[i])
    return i, t


def _w_of_chi(chi, cs, chi_top):
    c1, c2, c3, c4 = (np.asarray(x, float) for x in cs)
    chi = np.asarray(chi, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.select([chi >= c1, chi >= c2, chi >= c3, chi >= c4],
                         [1 + (chi - c1) / (chi_top - c1), (chi - c2) / (c1 - c2), -1 + (chi - c3) / (c2 - c3),
                          -2 + (chi - c4) / (c3 - c4)], default=-2 - (c4 - chi) / c4)


def _chi_of_w(w, cs, chi_top):
    c1, c2, c3, c4 = (np.asarray(x, float) for x in cs)
    w = np.asarray(w, float)
    return np.select([w >= 1, w >= 0, w >= -1, w >= -2],
                     [c1 + (w - 1) * (chi_top - c1), c2 + w * (c1 - c2), c3 + (w + 1) * (c2 - c3),
                      c4 + (w + 2) * (c3 - c4)], default=c4 * (1 + (w + 2)))


def _w_of_b(b, p, sig):
    b = np.asarray(b, float)
    return np.where(b <= 1, p + sig - b * sig, p - (b - 1))


def _lt_corner(LT, a_, s_, f_, il, tl, k):
    v0, v1 = LT[a_, s_, f_, il, k], LT[a_, s_, f_, il + 1, k]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        return np.where(tl <= 0, v0, np.where(tl >= 1, v1, np.log10((1 - tl) * 10.0 ** v0 + tl * 10.0 ** v1)))


_MODELS = {}


def _load_cached(path):
    if path not in _MODELS:
        _MODELS[path] = ChiSR8(path)
    return _MODELS[path]


class ChiSR8:
    def __init__(self, path):
        self.path = os.path.abspath(path)
        with np.load(self.path) as z:
            self._read(z)

    def __reduce__(self):
        # pickle には表の場所だけを入れる(表はメモリの上で約 0.5 GB)。受け取った側が同じファイルを一度だけ読む
        return (_load_cached, (self.path,))

    def _read(self, z):
        for k in _CONSTS:
            setattr(self, k, float(z[k]))
        self.KI_BLOCK = int(z["KI_BLOCK"])
        self.LF_NODES, self.M_NODES, self.P8, self.G_LT = (z[k].astype(float) for k in ("LF_NODES", "M_NODES", "P8", "G_LT"))
        self._crit_la = np.log(z["crit_alpha"].astype(float))
        self._crit_c = z["crit_c"].astype(float)
        self.provenance = str(z["provenance"])
        self.tab = {}
        for p, tg in _PIECES:
            nr = z[f"nreach_{tg}"].astype(np.int64)
            codes = np.cumsum(z[f"LTd_{tg}"], axis=-1, dtype=np.uint16)        # 符号は 65534 以下なので、あふれない
            codes[np.arange(codes.shape[-1]) >= nr[..., None]] = 65535
            codes[..., 0] = np.where(nr > 0, 0, 65535)
            self.tab[p] = dict(LT=_LT(codes, self.LT_LO, self.LT_STEP), RZ=z[f"RZ_{tg}"], status=z[f"status_{tg}"],
                               tau_valid=z[f"tau_valid_{tg}"], a_nodes=z[f"A_NODES_{tg}"].astype(float),
                               s_nodes=z[f"S_NODES_{tg}"].astype(float), KI=z[f"KI_{tg}"], KS=z[f"KS_{tg}"],
                               und=z[f"und_{tg}"] if f"und_{tg}" in z else None)
        self._Ln = self.L_of_M(self.M_NODES)
        self.LF_MIN = float(z["LF_MIN"]) if "LF_MIN" in z else None
        self.EARLY5 = tuple(float(x) for x in z["EARLY5"]) if "EARLY5" in z else None

    # ---------- 部品(外から使ってよい) ----------
    def alpha(self, M, mu):
        """alpha = G M mu / (hbar c)。M は太陽質量、mu は eV。"""
        return self.TSUN * np.asarray(M, float) * np.asarray(mu, float) / self.HBAR_EVS

    def L_of_M(self, M):
        return np.log(self.N0 * np.asarray(M, float) ** 2)

    def chic(self, a, m):
        """臨界スピン(m = 1: 211、2: 322、3: 433、4: 544)。alpha は 0.003--0.52(表の範囲。外は ValueError)。"""
        return self._crit(np.asarray(a, float))[m - 1]

    def _crit(self, a):
        x = np.log(a)
        if np.any(x < self._crit_la[0] - 1e-12) or np.any(x > self._crit_la[-1] + 1e-12):
            raise ValueError("alpha が臨界の表(0.003-0.52)の外")
        return tuple(np.interp(x, self._crit_la, self._crit_c[:, m]) for m in range(4))

    def _crit1_low(self, a):
        tab = np.interp(np.log(np.maximum(a, _CRIT_LO)), self._crit_la, self._crit_c[:, 0])
        ap = a * (1 - a ** 2 / 8.0)
        return np.where(a >= _CRIT_LO, tab, 4 * ap / (1 + 4 * ap ** 2))

    @staticmethod
    def _g211(a, chi):
        """211 の超放射の率 / mu(占有数の率。1908.10370 の式 2.32。alpha < 0.008 でだけ使う)。"""
        rp = 1.0 + np.sqrt(1.0 - chi ** 2)
        w = a * (1 - a ** 2 / 8.0 - a ** 4 / 128.0 + (-6.0 / 3.0 + 2.0 / 2.0) * a ** 4 / 8.0 + (16.0 / 24.0) * chi * a ** 5 / 8.0)
        g = (1 - chi ** 2) + (chi - 2 * rp * w) ** 2
        return 4.0 * rp * (1.0 / 48.0) * g * (chi / (2 * rp) - w) * a ** 8

    # ---------- 表の引き方 ----------
    def _corner_b(self, LT, RZ, a_, s_, f_, il, tl, lq):
        """一つの角の節(M は混ぜる)の、時刻 lq での進み具合 b と準位の番号。"""
        P8, G = self.P8, self.G_LT
        n = len(lq)
        nK = LT.shape[-1]
        lo = np.zeros(n, int)
        hi = np.full(n, nK)
        while np.any(hi - lo > 1):
            mid = (lo + hi) // 2
            v = _lt_corner(LT, a_, s_, f_, il, tl, np.minimum(mid, nK - 1))
            r = (hi - lo > 1) & (np.nan_to_num(v, nan=np.inf) <= lq)
            lo = np.where(r, mid, lo)
            hi = np.where((hi - lo > 1) & ~r, mid, hi)
        nxt = np.minimum(lo + 1, nK - 1)
        l0 = np.where(lo == 0, -np.inf, _lt_corner(LT, a_, s_, f_, il, tl, lo))
        l1 = _lt_corner(LT, a_, s_, f_, il, tl, nxt)
        ok1 = np.isfinite(l1) & (nxt > lo) & np.isfinite(l0) & (l1 > l0)
        with np.errstate(invalid="ignore", divide="ignore"):
            fr = np.clip(np.where(ok1, (lq - l0) / (l1 - l0), 0.0), 0, 1)
        benv = P8[lo] + fr * (P8[nxt] - P8[lo])
        ilr = np.where(tl < 0.5, il, il + 1)
        j = np.nan_to_num(np.clip((lq - G[0]) / (G[1] - G[0]), 0, len(G) - 1.000001), nan=0.0)
        j0 = np.floor(j).astype(int)
        u = j - j0
        rv = (1 - u) * RZ[a_, s_, f_, ilr, j0] + u * RZ[a_, s_, f_, ilr, np.minimum(j0 + 1, len(G) - 1)]
        return benv - np.nan_to_num(rv, nan=0.0), lo

    def _core(self, T, alpha, sig, p, f_gev, M, mu_eV, cs, t):
        """年齢 T のスピン。返り値: (chi, blocked)。blocked は補間が止まった点(重みのある角の節のどれかが次の準位に届かない)。"""
        P8, G = self.P8, self.G_LT
        LT, RZ, a_nodes, s_nodes, lf_nodes = t["LT"], t["RZ"], t["a_nodes"], t["s_nodes"], self.LF_NODES
        n = len(T)
        lq = np.log10(np.maximum(mu_eV * T, 1e-300))
        lf_c = np.clip(np.log10(f_gev), lf_nodes[0], lf_nodes[-1])
        ia, ta = _bracket(np.log(alpha), np.log(a_nodes))
        js, ts = _bracket(np.log(np.maximum(sig, 1e-300)), np.log(s_nodes))
        kf, tf = _bracket(lf_c, lf_nodes)
        il, tl = _bracket(self.L_of_M(M), self._Ln)
        corners = []
        for da in (0, 1):
            for ds in (0, 1):
                for df in (0, 1):
                    wc = (ta if da else 1 - ta) * (ts if ds else 1 - ts) * (tf if df else 1 - tf)
                    corners.append((ia + da, js + ds, kf + df, wc))

        def at(k):
            tot = np.zeros(n)
            bad = np.zeros(n, bool)
            for (a_, s_, f_, wc) in corners:
                v = _lt_corner(LT, a_, s_, f_, il, tl, k)
                pos = wc > 0
                bad |= pos & np.isnan(v)
                tot += np.where(pos, wc * np.nan_to_num(v, nan=0.0, neginf=-1e30), 0.0)
            return np.where(bad, np.nan, tot)

        nK = LT.shape[-1]
        lo = np.zeros(n, int)
        hi = np.full(n, nK)
        while np.any(hi - lo > 1):
            mid = (lo + hi) // 2
            v = at(np.minimum(mid, nK - 1))
            r = (hi - lo > 1) & (v <= lq)
            lo = np.where(r, mid, lo)
            hi = np.where((hi - lo > 1) & ~r, mid, hi)
        kk = lo
        nxt = np.minimum(kk + 1, nK - 1)
        l0 = np.where(kk == 0, -np.inf, at(kk))
        l1 = at(nxt)
        ok1 = np.isfinite(l1) & (nxt > kk) & np.isfinite(l0) & (l1 > l0)
        with np.errstate(invalid="ignore", divide="ignore"):
            fr = np.clip(np.where(ok1, (lq - l0) / (l1 - l0), 0.0), 0, 1)
        benv = P8[kk] + fr * (P8[nxt] - P8[kk])
        d = np.where(np.isfinite(l0), lq - l0, 0.0)
        rz = np.zeros(n)
        ex = np.zeros(n)
        for (a_, s_, f_, wc) in corners:
            pos = wc > 0
            bc, _ = self._corner_b(LT, RZ, a_, s_, f_, il, tl, lq)
            ex += np.where(pos, wc * np.maximum(bc - P8[kk], 0.0), 0.0)
            pk = pos & (kk > 0)
            if not pk.any():
                continue
            for il_, wl in ((il, 1 - tl), (il + 1, tl)):
                tk = LT[a_, s_, f_, il_, kk]
                tn = LT[a_, s_, f_, il_, nxt]
                tc = tk + d
                tc = np.where(np.isfinite(tn) & (nxt > kk), np.minimum(tc, tn), tc)
                j = np.nan_to_num(np.clip((tc - G[0]) / (G[1] - G[0]), 0, len(G) - 1.000001), nan=0.0)
                j0 = np.floor(j).astype(int)
                u = j - j0
                r0 = RZ[a_, s_, f_, il_, j0]
                r1 = RZ[a_, s_, f_, il_, np.minimum(j0 + 1, len(G) - 1)]
                rz += np.where(pk, wc * wl * np.nan_to_num((1 - u) * r0 + u * r1, nan=0.0), 0.0)
        # 補間が止まった所: 全部の角の節が届いている最後の準位で止め、それを自分の時刻ですでに越えた角の節の超過分だけを足す
        blocked = np.isnan(l1) & (nxt > kk)
        b = np.where(blocked, P8[kk] + ex, benv - rz)
        return np.asarray(_chi_of_w(_w_of_b(b, p, sig), cs, self.CHI_TOP), float), blocked

    def _corner_scan(self, t, p, tau, a, sig, f, M, cs, lq):
        """重みのある角の節を回って、有効か、角の節の値の最小・最大、角の節がいる準位の範囲、使える tau の上限を出す。"""
        an, sn, lfn = t["a_nodes"], t["s_nodes"], self.LF_NODES
        LT, RZ = t["LT"], t["RZ"]
        ia, ta = _bracket(np.log(a), np.log(an))
        js, ts = _bracket(np.log(sig), np.log(sn))
        kf, tf = _bracket(np.clip(np.log10(f), lfn[0], lfn[-1]), lfn)
        il, tl = _bracket(self.L_of_M(M), self._Ln)
        n = len(a)
        ok = np.ones(n, bool)
        lim = np.full(n, self.TAU_MAX / self.MARGIN)
        vmin = np.full(n, np.inf)
        vmax = np.full(n, -np.inf)
        kmin = np.full(n, 10 ** 9)
        kmax = np.zeros(n, int)
        und = np.zeros(n, bool)                # 重みのある角の節に、「未確定」の印の節がある
        corners = []
        for da in (0, 1):
            for ds in (0, 1):
                for df in (0, 1):
                    wc = (ta if da else 1 - ta) * (ts if ds else 1 - ts) * (tf if df else 1 - tf)
                    a_, s_, f_ = ia + da, js + ds, kf + df
                    pos = wc > 0
                    for il_, wl in ((il, 1 - tl), (il + 1, tl)):
                        st, tv = t["status"][a_, s_, f_, il_], t["tau_valid"][a_, s_, f_, il_]
                        good = (st == 0) | ((st == 1) & (tv >= self.MARGIN * tau))
                        ok &= ~((wc * wl > 0) & ~good)
                        node = np.where(st == 0, np.inf, np.where(st == 1, tv.astype(float) / self.MARGIN, 0.0))
                        lim = np.where(wc * wl > 0, np.minimum(lim, node), lim)
                        if t["und"] is not None:
                            und |= (wc * wl > 0) & t["und"][a_, s_, f_, il_]
                    bc, kc = self._corner_b(LT, RZ, a_, s_, f_, il, tl, lq)
                    xc = np.asarray(_chi_of_w(_w_of_b(bc, p, sig), cs, self.CHI_TOP), float)
                    vmin = np.where(pos, np.minimum(vmin, xc), vmin)
                    vmax = np.where(pos, np.maximum(vmax, xc), vmax)
                    kmin = np.where(pos, np.minimum(kmin, kc), kmin)
                    kmax = np.where(pos, np.maximum(kmax, kc), kmax)
                    corners.append((a_, s_, f_, pos))
        return dict(ia=ia, js=js, kf=kf, il=il, ts=ts, tf=tf, ok=ok, lim=lim, vmin=vmin, vmax=vmax, kmin=kmin, kmax=kmax, corners=corners, und=und)

    def _flags(self, t, p, sc, c, blocked, T, a, sig, f, M, mu, cs):
        """印 5 の規則。sharp: 角の節の値の幅が THETA_V を越え、しかも段差の時刻が両隣を結ぶ直線から THETA_K [dex] 以上ずれる。
        kink: 段差の時刻が alpha の節のあいだで折れていて、その分だけ時刻をずらすと値が THETA_SW より変わる。または、補間が
        止まった所で角の節の値の幅が THETA_P を越える。"""
        KI, KS = t["KI"], t["KS"]
        n = len(a)
        il = sc["il"]
        b0 = np.clip(sc["kmin"] // self.KI_BLOCK, 0, KI.shape[-1] - 1)
        b1 = np.clip((sc["kmax"] + 1) // self.KI_BLOCK, 0, KI.shape[-1] - 1)
        nblk = int(np.max(b1 - b0)) + 1 if n else 0
        kmaxv = np.zeros(n)
        for (a_, s_, f_, pos) in sc["corners"]:
            for il_ in (il, il + 1):
                for d in range(nblk):
                    bb = np.minimum(b0 + d, b1)
                    kmaxv = np.where(pos, np.maximum(kmaxv, KI[a_, s_, f_, il_, bb] * self.KI_STEP), kmaxv)
        dq = np.zeros(n)
        for ds in (0, 1):
            for df in (0, 1):
                pos = ((sc["ts"] if ds else 1 - sc["ts"]) * (sc["tf"] if df else 1 - sc["tf"])) > 0
                for il_ in (il, il + 1):
                    for d in range(nblk):
                        bb = np.minimum(b0 + d, b1)
                        dq = np.where(pos, np.maximum(dq, KS[sc["ia"], sc["js"] + ds, sc["kf"] + df, il_, bb] * self.KS_STEP), dq)
        kq = np.zeros(n, bool)
        mk = np.flatnonzero(dq > self.KS_MIN)
        if len(mk):
            sh = 10.0 ** np.minimum(dq[mk], self.KS_CAP)
            dv = np.zeros(len(mk))
            csm = tuple(x[mk] for x in cs)
            for Ts in (T[mk] * sh, T[mk] / sh):
                cs_, _ = self._core(Ts, a[mk], sig[mk], p, f[mk], M[mk], mu[mk], csm, t)
                dv = np.fmax(dv, np.abs(cs_ - c[mk]))
            kq[mk] = ~(dv <= self.THETA_SW)
        spread = sc["vmax"] - sc["vmin"]
        sharp = (spread > self.THETA_V) & (kmaxv > self.THETA_K)
        kink = kq | (blocked & (spread > self.THETA_P))
        if self.EARLY5 is not None:
            # 印 5 を早く始める。(1) 段差の時刻の曲がりが大きい所(k2 [dex] 以上)では、角の節の値の幅が v2 を越えたら印 5。
            # (2) 崖: 時刻を exp(±dt) 倍ずらすと値が thc より変わる年齢は印 5。
            v2, k2, dt, thc = self.EARLY5
            sharp = sharp | ((spread > v2) & (kmaxv > k2))
            g = np.zeros(n)
            for Ts in (T * np.exp(dt), T * np.exp(-dt)):
                cs_, _ = self._core(Ts, a, sig, p, f, M, mu, cs, t)
                g = np.fmax(g, np.abs(cs_ - c))
            kink = kink | (g > thc)
        return sharp | kink

    # ---------- 呼び出し ----------
    @staticmethod
    def _check(M, chi0, T_yr, mu_eV, f_gev):
        for name, x in (("M", M), ("chi0", chi0), ("T_yr", T_yr), ("mu_eV", mu_eV), ("f_GeV", f_gev)):
            if not np.all(np.isfinite(x)):
                raise ValueError(f"{name} に有限でない値がある")
        if np.any((chi0 < 0) | (chi0 >= 1)):
            raise ValueError("chi0 は 0 <= chi0 < 1")
        if np.any(M <= 0) or np.any(mu_eV <= 0) or np.any(f_gev <= 0) or np.any(T_yr < 0):
            raise ValueError("M, mu_eV, f_GeV は正、T_yr は 0 以上")

    def __call__(self, M, chi0, T_yr, mu_eV, f_gev):
        chi, reg, _, _ = self._eval(M, chi0, T_yr, mu_eV, f_gev)
        return chi, reg

    def bounds(self, M, chi0, T_yr, mu_eV, f_gev):
        """両端 (lo, hi) と印。印 3・5 の標本を、この両端で挟む。"""
        _, reg, lo, hi = self._eval(M, chi0, T_yr, mu_eV, f_gev)
        return lo, hi, reg

    def _eval(self, M, chi0, T_yr, mu_eV, f_gev):
        M, chi0, T_yr, mu_eV, f_gev = np.broadcast_arrays(*[np.asarray(x, float) for x in (M, chi0, T_yr, mu_eV, f_gev)])
        shape = M.shape
        M, chi0, T, mu, f = (x.ravel().copy() for x in (M, chi0, T_yr, mu_eV, f_gev))
        self._check(M, chi0, T, mu, f)
        n = len(M)
        a = self.alpha(M, mu)
        tau = mu * T
        lfn = self.LF_NODES
        fc = np.clip(f, 10.0 ** lfn[0], 10.0 ** lfn[-1])
        chi = chi0.copy()
        reg = np.full(n, 3)
        lo = np.zeros(n)                       # 表の alpha の範囲の外では、下の端は 0(何も言えない)
        hi = chi0.copy()
        # alpha < 0.008: 211 の雲が年齢のうちに育たなければ、何も起きない
        i = np.flatnonzero(a < self.A_LO)
        if len(i):
            nosr = chi0[i] <= self._crit1_low(a[i])
            efold = self._g211(a[i], np.minimum(chi0[i], self.CHI_TOP)) * (mu[i] / self.HBAR_EVS) * (T[i] * self.YR)
            quiet = nosr | (efold < self.L_of_M(M[i]) - self.E_MARGIN)
            reg[i[quiet]] = 0
            lo[i[quiet]] = chi0[i[quiet]]
        # 表の alpha の範囲
        mid = np.flatnonzero((a >= self.A_LO) & (a <= self.A_HI))
        if len(mid):
            cs = self._crit(a[mid])
            w0 = np.asarray(_w_of_chi(chi0[mid], cs, self.CHI_TOP), float)
            lo[mid] = np.minimum(chi0[mid], self.LOW_FRAC * cs[3])
            top = chi0[mid] > self.CHI_TOP
            below = ~top & (w0 <= -2)
            reg[mid[below]] = 0
            lo[mid[below]] = chi0[mid[below]]
            pp = np.where(top | below, -9, np.ceil(w0) - 1).astype(int)
            sg = w0 - pp
            for p, t in self.tab.items():
                sel = np.flatnonzero(pp == p)
                if len(sel) == 0:
                    continue
                an, sn = t["a_nodes"], t["s_nodes"]
                q = mid[sel]
                nonode = a[q] < an[0]                    # 節のいちばん下より小さい alpha: 雲が表の範囲のうちに育たない
                reg[q[nonode]] = 0
                lo[q[nonode]] = chi0[q[nonode]]
                ins = (~nonode & (a[q] <= an[-1]) & (sg[sel] >= sn[0]) & (sg[sel] <= sn[-1]) & (M[q] >= self.M_NODES[0])
                       & (M[q] <= self.M_NODES[-1]))
                if self.LF_MIN is not None:              # 表から外した f の範囲: 表を引かない(印 3 のまま)
                    ins &= f[q] >= 10.0 ** self.LF_MIN
                k = np.flatnonzero(ins)
                if len(k) == 0:
                    continue
                qq, sig = q[k], sg[sel][k]
                csq = tuple(x[sel][k] for x in cs)
                lq = np.log10(np.maximum(tau[qq], 1e-300))
                sc = self._corner_scan(t, p, tau[qq], a[qq], sig, fc[qq], M[qq], csq, lq)
                c, blk = self._core(T[qq], a[qq], sig, p, fc[qq], M[qq], mu[qq], csq, t)
                valid = sc["ok"] & (tau[qq] <= self.TAU_MAX / self.MARGIN) & np.isfinite(c)
                v = np.flatnonzero(valid)
                if len(v):
                    # 印は内側の点の全部で出し、有効な点でだけ使う(有効でない点の値は使わない)
                    f5 = (self._flags(t, p, sc, c, blk, T[qq], a[qq], sig, fc[qq], M[qq], mu[qq], csq) | sc["und"])[v]
                    cv = np.minimum(c[v], chi0[qq[v]])       # 丸めで chi0 を 1e-16 越えることがあるので止める
                    chi[qq[v]] = cv
                    reg[qq[v]] = np.where(f5, 5, 1)
                    lo[qq[v]] = np.where(f5, np.minimum(sc["vmin"][v], cv), cv)
                    hi[qq[v]] = np.where(f5, np.minimum(np.maximum(sc["vmax"][v], cv), chi0[qq[v]]), cv)
                # 有効でない点: 上の端 = 有効な最後の年齢の値
                u = np.flatnonzero(~valid & (sc["lim"] > 0))
                if len(u):
                    Tl = sc["lim"][u] / mu[qq[u]] * (1.0 - 1e-6)
                    cu, _ = self._core(Tl, a[qq[u]], sig[u], p, fc[qq[u]], M[qq[u]], mu[qq[u]], tuple(x[u] for x in csq), t)
                    good = np.isfinite(cu)
                    cu = np.minimum(cu, chi0[qq[u]])
                    chi[qq[u[good]]] = cu[good]
                    hi[qq[u[good]]] = cu[good]
                    lo[qq[u[good]]] = np.minimum(lo[qq[u[good]]], cu[good])
        return chi.reshape(shape), reg.reshape(shape), lo.reshape(shape), hi.reshape(shape)
