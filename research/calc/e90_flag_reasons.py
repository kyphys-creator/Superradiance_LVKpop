"""E90: 単体版 share/chi_sr8 が印 3・5 を付ける理由を、点ごとに分ける(2026-12-25)。図 1(E89)の線の切れ目の調べ。

  ~/miniforge3/bin/python3 e90_flag_reasons.py
単体版のクラスを継いで、印を決める途中の量(角の節が有効か、未確定の節にかかるか、印 5 の規則のどれが立ったか)を書き留める。
単体版の値と印は変えない(同じ入力で、元のクラスと同じ値・印を返すことを確かめる)。出力は out/e90_flag_reasons.json。
理由の名前:
  3_out      表の外(スピンの節の範囲の外、M の節の外、f < 10^11.25 GeV、alpha が節の上の端より大きい)
  3_partial  重みのある角の節に、その年齢まで解けていない節がある(または年齢が表の上の端より先)
  5_und      重みのある角の節に、未確定の節がある
  5_sharp    段差の時刻が節のあいだで大きく曲がり、角の節の値の幅が大きい(もとの規則と、早める規則)
  5_kink     段差の時刻の折れ(時刻をずらすと値が変わる)、または補間が止まった所で角の節の値の幅が大きい
  5_cliff    崖(時刻を 3% ずらすと値が 0.05 より変わる)
印 5 の理由は重なってよい。5_only_* は、その理由だけで印 5 になった点。
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SHARE = os.path.join(HERE, "..", "..", "share", "chi_sr8")
sys.path.insert(0, SHARE)
from chi_sr8 import ChiSR8  # noqa: E402

MU = 0.71e-12


class Diag(ChiSR8):
    def reasons(self, M, chi0, T, mu, f):
        """点ごとの印と理由(dict of bool 配列)。1 次元の配列で渡す。"""
        self._log = []
        chi, reg = self(M, chi0, T, mu, f)
        n = len(chi)
        key = {(float(m), float(t_), float(f_)): i for i, (m, t_, f_) in enumerate(zip(M, T, f))}
        assert len(key) == n, "同じ (M, T, f) の点が重なっている"
        out = {k: np.zeros(n, bool) for k in ("visited", "ok", "und", "sharp", "kink", "cliff")}
        for rec in self._log:
            idx = np.array([key[(float(m), float(t_), float(f_))] for m, t_, f_ in zip(rec["M"], rec["T"], rec["f"])], int)
            for k in ("ok", "und", "sharp", "kink", "cliff"):
                out[k][idx] = rec[k]
            out["visited"][idx] = True
        r = {"3_out": (reg == 3) & ~out["visited"], "3_partial": (reg == 3) & out["visited"]}
        for k in ("und", "sharp", "kink", "cliff"):
            r["5_" + k] = (reg == 5) & out[k]
            others = np.zeros(n, bool)
            for k2 in ("und", "sharp", "kink", "cliff"):
                if k2 != k:
                    others |= out[k2]
            r["5_only_" + k] = (reg == 5) & out[k] & ~others
        return chi, reg, r

    def _corner_scan(self, t, p, tau, a, sig, f, M, cs, lq):
        sc = super()._corner_scan(t, p, tau, a, sig, f, M, cs, lq)
        self._pending = dict(M=M.copy(), ok=sc["ok"].copy(), und=sc["und"].copy())
        return sc

    def _flags(self, t, p, sc, c, blocked, T, a, sig, f, M, mu, cs):
        # 元の _flags と同じ式を、規則ごとに分けて計算する(下の main で、合わせた結果が元と同じことを確かめる)
        full = super()._flags(t, p, sc, c, blocked, T, a, sig, f, M, mu, cs)
        saved = self.EARLY5
        self.EARLY5 = None
        base = super()._flags(t, p, sc, c, blocked, T, a, sig, f, M, mu, cs)   # もとの規則(sharp | kink)
        self.EARLY5 = saved
        n = len(a)
        spread = sc["vmax"] - sc["vmin"]
        KI = t["KI"]
        il = sc["il"]
        b0 = np.clip(sc["kmin"] // self.KI_BLOCK, 0, KI.shape[-1] - 1)
        b1 = np.clip((sc["kmax"] + 1) // self.KI_BLOCK, 0, KI.shape[-1] - 1)
        kmaxv = np.zeros(n)
        for (a_, s_, f_, pos) in sc["corners"]:
            for il_ in (il, il + 1):
                for d in range(int(np.max(b1 - b0)) + 1 if n else 0):
                    bb = np.minimum(b0 + d, b1)
                    kmaxv = np.where(pos, np.maximum(kmaxv, KI[a_, s_, f_, il_, bb] * self.KI_STEP), kmaxv)
        sharp = (spread > self.THETA_V) & (kmaxv > self.THETA_K)
        cliff = np.zeros(n, bool)
        if saved is not None:
            v2, k2, dt, thc = saved
            sharp = sharp | ((spread > v2) & (kmaxv > k2))
            g = np.zeros(n)
            for Ts in (T * np.exp(dt), T * np.exp(-dt)):
                cs_, _ = self._core(Ts, a, sig, p, f, M, mu, cs, t)
                g = np.fmax(g, np.abs(cs_ - c))
            cliff = g > thc
        base_sharp = (spread > self.THETA_V) & (kmaxv > self.THETA_K)
        kink = (base & ~base_sharp) | (full & ~sharp & ~cliff)           # sharp でも崖でもない分(もとの規則で sharp と重なる分は sharp に数える)
        assert np.array_equal(full, sharp | kink | cliff)
        self._log.append(dict(M=M.copy(), T=T.copy(), f=f.copy(), ok=self._pending["ok"], und=self._pending["und"], sharp=sharp, kink=kink, cliff=cliff))
        return full


def summarize(reg, r):
    n = reg.size
    d = dict(n=int(n), share_0_1=float(np.mean(reg <= 1)), share_3=float(np.mean(reg == 3)), share_5=float(np.mean(reg == 5)))
    for k, v in r.items():
        d[k] = float(np.mean(v))
    return d


def main():
    m = Diag(os.path.join(SHARE, "chi_sr8_tables.npz"))
    ref = ChiSR8(os.path.join(SHARE, "chi_sr8_tables.npz"))
    out = {}
    # (1) 図 1 の線: f = 10^13 GeV、chi0 = 0.7、年齢 4 通り
    MASS = np.geomspace(5.0, 60.0, 500)
    out["fig1"] = {}
    for T in (1e7, 1e8, 1e9, 1e10):
        Tt = np.full_like(MASS, T)
        ff = np.full_like(MASS, 1e13)
        chi, reg, r = m.reasons(MASS, np.full_like(MASS, 0.7), Tt, np.full_like(MASS, MU), ff)
        c0, r0 = ref(MASS, 0.7, T, MU, 1e13)
        assert np.array_equal(reg, r0) and np.array_equal(chi, c0)
        d = summarize(reg, r)
        for k, v in r.items():
            if v.any():
                d[k + "_mass"] = [float(MASS[v].min()), float(MASS[v].max())]
        out["fig1"]["%.0e" % T] = d
    # (2) 広がり: M と f の面(年齢 4 通り、chi0 3 通り)
    Mg = np.geomspace(5.0, 90.0, 240)
    LFg = np.linspace(11.25, 20.5, 75)
    MM, LL = np.meshgrid(Mg, LFg, indexing="ij")
    out["plane"] = {}
    bands = [(5, 20), (20, 30), (30, 40), (40, 60), (60, 90)]
    for chi0 in (0.3, 0.7, 0.9):
        for T in (1e7, 1e8, 1e9, 1e10):
            Mf, ff = MM.ravel(), 10.0 ** LL.ravel()
            # 同じ (M, T, f) が重ならないように、T は 1 つずつ
            chi, reg, r = m.reasons(Mf, np.full_like(Mf, chi0), np.full_like(Mf, T), np.full_like(Mf, MU), ff)
            d = summarize(reg, r)
            d["by_mass"] = {}
            for lo, hi in bands:
                s = (Mf >= lo) & (Mf < hi)
                d["by_mass"]["%d-%d" % (lo, hi)] = summarize(reg[s], {k: v[s] for k, v in r.items()})
            d["by_logf"] = {}
            for lo, hi in ((11.25, 13.5), (13.5, 16), (16, 20.51)):
                s = (LL.ravel() >= lo) & (LL.ravel() < hi)
                d["by_logf"]["%g-%g" % (lo, hi)] = summarize(reg[s], {k: v[s] for k, v in r.items()})
            out["plane"]["chi0=%.1f,T=%.0e" % (chi0, T)] = d
    # (3) 図 1 の線を f を変えて: 年齢は f^-2 でずらす(f = 10^13 GeV で 10^7〜10^10 yr にあたる 4 本)
    out["fig1_vs_f"] = {}
    for lf in (12.5, 13.0, 13.25, 13.5, 14.0, 15.0):
        tot = dict(n=0, flagged=0, und=0, sharp=0, kink=0, cliff=0, partial=0)
        for T13 in (1e7, 1e8, 1e9, 1e10):
            T = min(T13 * 10.0 ** (2 * (13.0 - lf)), 1.4e10)
            chi, reg, r = m.reasons(MASS, np.full_like(MASS, 0.7), np.full_like(MASS, T), np.full_like(MASS, MU), np.full_like(MASS, 10.0 ** lf))
            tot["n"] += len(MASS); tot["flagged"] += int(np.sum(reg > 1)); tot["partial"] += int(np.sum(reg == 3))
            for k in ("und", "sharp", "kink", "cliff"):
                tot[k] += int(np.sum(r["5_" + k]))
        out["fig1_vs_f"]["%.2f" % lf] = tot
        print("fig1_vs_f", lf, tot)
    json.dump(out, open(os.path.join(HERE, "out", "e90_flag_reasons.json"), "w"), indent=1)
    for T, d in out["fig1"].items():
        print("fig1", T, {k: (round(v, 3) if isinstance(v, float) else [round(x, 1) for x in v]) for k, v in d.items() if k != "n" and v})
    for k, d in out["plane"].items():
        print(k, {a: round(b, 3) for a, b in d.items() if isinstance(b, float) and b})
        print("   by mass:", {a: (round(b["share_3"], 3), round(b["share_5"], 3)) for a, b in d["by_mass"].items()})


if __name__ == "__main__":
    main()
