"""E85: 新しい表(reftab8_wm_20261218.npz)を単体版の形に詰めて、候補を out/work/e85_cand/ に作り、確かめる。share/chi_sr8 は書き換えない。
候補の単体版 out/work/e85_cand/chi_sr8.py は、share/chi_sr8/chi_sr8.py の写しに 2 点を足したもの:
  未確定の印 und の節に重みがかかる点は印 5(E85)。log10 f < LF_MIN = 11.25 は表を引かず印 3(D24)。
  印 5 を早く始める規則(EARLY5。節のあいだを直接解いた点との照合 e85_offnode.py から。E85)。
確かめ(外れたら AssertionError):
  1. 単体版(候補)とプロジェクト版 chisr8 が、値・印・両端でビット単位で一致(広い範囲 20 万、集団らしい範囲 20 万)。
  2. 詰めた表と束ねた表(float32)を引いた値の差が 0.005 以下で、有効かどうかが一致(log10 f >= 11.25)。
  3. 未確定の節: 印 1 の点は、重みのある角に未確定の節を 1 つも持たない(別に書いた添字の計算で確かめる)。未確定の節を角に持つ点の印は 0・3・5 だけ。
  4. log10 f < 11.25 の点の印は 0 か 3 だけ。
  5. 両端の順(lo <= chi <= hi <= chi0)、印 0・1 は lo = hi = chi。
実行(research/calc から): ~/miniforge3/bin/python3 e85_export.py  → out/work/e85_cand/chi_sr8_tables.npz、out/e85_export.json
"""
import importlib.util
import json
import os
import sys

import numpy as np

import chisr8
import export_chisr8 as X
import reftab as R
import reftab8 as R8
import sr

TAB = "out/work/reftab8_wm_20261218.npz"
CAND = "out/work/e85_cand"
LF_MIN = 11.25
EARLY5 = (0.006, 0.3, 0.03, 0.05)   # 印 5 を早く始める規則の定数(THETA_V2, THETA_K2 [dex], CLIFF_DT, THETA_C)。chisr8._flags


def main(cand=CAND, report="out/e85_export.json", extra_und=None):
    """extra_und = {区分の札: 束ねた表の節の形の bool 配列} を渡すと、未確定の印に足す(E110)。既定の引数なら E85 と同じ。"""
    CAND = cand
    arrs = chisr8.pack(TAB, lf_min=LF_MIN, early5=EARLY5)
    for tg, mk in (extra_und or {}).items():
        a0 = int(np.flatnonzero(np.isin(R8.A_NODES, arrs[f"A_NODES_{tg}"]))[0])
        arrs[f"und_{tg}"] = arrs[f"und_{tg}"] | mk[a0:a0 + arrs[f"und_{tg}"].shape[0]]
    path = os.path.join(CAND, "chi_sr8_tables.npz")
    np.savez_compressed(path, **arrs)
    spec = importlib.util.spec_from_file_location("chi_sr8_cand", os.path.join(CAND, "chi_sr8.py")); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    model = mod.ChiSR8(path); tab = chisr8.unpack(arrs)
    rep = dict(table=TAB, size_MB=round(os.path.getsize(path) / 1e6, 1), und_nodes=int(arrs["und_p1"].sum()), LF_MIN=LF_MIN, EARLY5=list(EARLY5))
    # 1, 4, 5
    for name, fn, seed in (("broad", X.sample_broad, 81), ("population", X.sample_pop, 82)):
        args = fn(np.random.default_rng(seed), 200000); nd = 0; out = []
        for i in range(0, 200000, 50000):
            o, d = X.both(model, tab, *[x[i:i + 50000] for x in args]); out.append(o); nd += d
        c, r, lo, hi = (np.concatenate([o[k] for o in out]) for k in range(4)); c0, f = args[1], args[4]
        assert nd == 0, (name, nd)
        assert set(np.unique(r)) <= {0, 1, 3, 5}
        assert np.all(lo <= hi) and np.all((c >= lo) & (c <= hi)) and np.all(hi <= c0)
        assert np.all((lo == c) & (hi == c) | np.isin(r, (3, 5))) and np.all(c[r == 0] == c0[r == 0])
        low = np.log10(f) < LF_MIN
        assert set(np.unique(r[low])) <= {0, 3}, np.unique(r[low])
        rep[name] = dict(n=200000, mismatches=nd, regime_share=X.shares(r), regime_share_f_ge_11p25=X.shares(r[~low]), n_f_lt_11p25=int(low.sum()))
    # 2
    tab0 = R8.load_table(TAB); rng = np.random.default_rng(84); n = 300000
    M, c0, T, mu, f = (np.exp(rng.uniform(np.log(5), np.log(100), n)), rng.uniform(0, 0.99, n), np.exp(rng.uniform(np.log(1e6), np.log(1.4e10), n)),
                       np.exp(rng.uniform(np.log(0.2e-12), np.log(2e-12), n)), 10 ** rng.uniform(LF_MIN, 20.5, n))
    a = sr.alpha_of(M, mu); m = np.flatnonzero((a >= R8.A_NODES[0]) & (a <= R8.A_NODES[-1]))
    c1 = np.empty(len(m)); v1 = np.empty(len(m), bool)
    for i in range(0, len(m), 20000):
        s = m[i:i + 20000]; c1[i:i + 20000], v1[i:i + 20000], _, _, _ = R8.lookup8(tab0, T[s], a[s], c0[s], f[s], M[s], mu[s])
    cs, rs = model(M[m], c0[m], T[m], mu[m], f[m]); v2 = np.isin(rs, (1, 5)); d = np.abs(cs - c1)[v1 & v2]
    rep["packing"] = dict(n=int(len(m)), validity_mismatch=int(np.sum(v1 != v2)), max_dchi=float(d.max()), valid_share=round(float(v1.mean()), 4))
    assert rep["packing"]["validity_mismatch"] == 0 and rep["packing"]["max_dchi"] <= 0.005, rep["packing"]
    # 3: 未確定の節のまわりをねらった標本。角の添字は、ここで別に計算する
    z = np.load(TAB); und = z["und_p1"]; A, Sn, LF, Mn = z["A_NODES"], z["S_NODES_p1"], z["LF_NODES"], z["M_NODES"]
    rng = np.random.default_rng(86); n = 400000
    al = np.exp(rng.uniform(np.log(A[28]), np.log(A[43]), n)); M = np.exp(rng.uniform(np.log(1.0), np.log(300.0), n)); mu = al * sr.HBAR_EVS / (sr.TSUN * M)
    f = 10 ** rng.uniform(11.25, 13.6, n); T = np.exp(rng.uniform(np.log(1e3), np.log(1.4e10), n)); c0 = rng.uniform(0.3, 0.995, n)
    c, r = model(M, c0, T, mu, f); lo, hi, r2 = model.bounds(M, c0, T, mu, f); assert np.array_equal(r, r2)
    cr = R8.crit(al); w0 = np.asarray(R8.w_of_chi(c0, cr), float); pp = np.ceil(w0) - 1; sig = w0 - pp
    p1 = (pp == 1) & (c0 <= R8.CHI_TOP) & (sig >= Sn[0]) & (sig <= Sn[-1])
    def br(x, nodes):
        x = np.clip(x, nodes[0], nodes[-1]); i = np.clip(np.searchsorted(nodes, x, side="right") - 1, 0, len(nodes) - 2); return i, (x - nodes[i]) / (nodes[i + 1] - nodes[i])
    ia, ta = br(np.log(al), np.log(A)); js, ts = br(np.log(sig), np.log(Sn)); kf, tf = br(np.log10(f), LF); il, tl = br(R.L_of_M(M), R.L_of_M(Mn))
    touch = np.zeros(n, bool)
    for da, wa in ((0, 1 - ta), (1, ta)):
        for ds, ws in ((0, 1 - ts), (1, ts)):
            for df, wf in ((0, 1 - tf), (1, tf)):
                for dl, wl in ((0, 1 - tl), (1, tl)):
                    touch |= (wa * ws * wf * wl > 0) & und[ia + da, np.clip(js + ds, 0, len(Sn) - 1), kf + df, il + dl]
    touch &= p1
    assert not np.any(touch & (r == 1)), int(np.sum(touch & (r == 1)))
    assert set(np.unique(r[touch])) <= {0, 3, 5}
    rep["undetermined"] = dict(n=n, piece1=int(p1.sum()), touching_und=int(touch.sum()), regime_of_touching={str(k): int((r[touch] == k).sum()) for k in (0, 3, 5)},
                               regime_share_piece1=X.shares(r[p1]), flag5_width_median=float(np.median((hi - lo)[touch & (r == 5)])), flag5_width_max=float((hi - lo)[touch & (r == 5)].max()))
    json.dump(rep, open(report, "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
