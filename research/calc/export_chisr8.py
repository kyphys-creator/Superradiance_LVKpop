"""chi_SR の 8 準位版の単体パッケージ(share/chi_sr8/)に入れる表を書き出し、単体版を確かめる(2026-11-29)。

確かめること(どれかが外れたら AssertionError で止まる):
  1. 単体版(share/chi_sr8/chi_sr8.py、numpy だけ)とプロジェクト版(calc/chisr8.py、reftab8 の部品)が、値・印・両端で
     ビット単位で一致する: 広い範囲の無作為な 20 万個と、集団らしい範囲の 20 万個。警告は例外にして呼ぶ。
  2. 詰めた表(log10 tau を uint16、戻りを float16)と、束ねた表 out/reftab8.npz(float32)の引いた値の差が 0.005 以下で、
     有効かどうかが一致する(out/reftab8.npz がある計算機でだけ)。
  3. 基準の曲線 refs8(E25。322・433・544 から育つ BH と、544 の臨界より下の 4,619 点)と、印 0・1 の値を、約束の物差し
     (時刻のずれ 2% を許した |dchi| <= 0.03)で比べる。直す前の解き手で誤っていた基準の点は、解き直した曲線
     (out/work/refs8_fixed_points.npz)に替える。基準の曲線 out/work/refs8_merged.npz がある計算機でだけ。
  4. E27 の直接の解(211 から育つ BH を含む 53 点、out/e27_direct.json・e27_direct_half.json)と、印 0・1 の年齢で比べる。
  5. 端の入力: T = 0 で chi0、f は表の範囲に止まる、alpha > 0.5・chi0 > 0.995・M が 1--300 Msun の外は印 3、
     alpha < 0.008 の規則、範囲の外の入力は ValueError、pickle、スカラーの入力。
  6. alpha < 0.008 で使う 211 の率の解析式が、多倍長の率と合う。
出力: share/chi_sr8/chi_sr8_tables.npz(中身が変わらないときは書き直さない)、share/chi_sr8/selftest.npz(渡した先の計算機で
      値と印を照らすための入力 5000 個と出力)、calc/out/export_chisr8.json(確かめの数)
実行: cd research && ~/miniforge3/bin/python3 calc/export_chisr8.py
"""
import json
import os
import pickle
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
PKG = os.path.join(HERE, "..", "..", "share", "chi_sr8")
sys.path.insert(0, PKG)
import chisr8  # noqa: E402
import reftab8 as R8  # noqa: E402
import sr  # noqa: E402

TAB = os.path.join(HERE, "out", "reftab8.npz")
PATH = os.path.join(PKG, "chi_sr8_tables.npz")
TOL, DELTA = 0.03, 0.02


def write_tables():
    """表を書き出す。束ねた表がない計算機では、書き出し済みの表をそのまま使う。"""
    if not os.path.exists(TAB):
        assert os.path.exists(PATH), "束ねた表も、書き出し済みの表もない"
        return "kept (no merged table on this machine)"
    arrs = chisr8.pack(TAB)
    if os.path.exists(PATH):
        with np.load(PATH) as z:
            same = set(z.files) == set(arrs) and all(np.array_equal(np.asarray(z[k]), np.asarray(arrs[k]), equal_nan=(np.asarray(arrs[k]).dtype.kind == "f"))
                                                     for k in arrs)
        if same:
            return "unchanged"
    np.savez_compressed(PATH, **arrs)
    return "written"


def strict(fn):
    def call(*args, **kw):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            return fn(*args, **kw)
    return call


def both(model, tab, M, c0, T, mu, f):
    """二つの版を呼んで、ビット単位で比べる。返り値は単体版の (chi, regime, lo, hi) と、違いの数。"""
    cp, rp, lp, hp = strict(chisr8.chi_sr8)(tab, M, c0, T, mu, f, with_bounds=True)
    cs, rs = strict(model)(M, c0, T, mu, f)
    ls, hs, rs2 = strict(model.bounds)(M, c0, T, mu, f)
    nd = int(np.sum(cp != cs) + np.sum(rp != rs) + np.sum(lp != ls) + np.sum(hp != hs) + np.sum(rs != rs2))
    return (cs, rs, ls, hs), nd


def sample_broad(rng, n):
    return (np.exp(rng.uniform(np.log(1.5), np.log(250), n)), rng.uniform(0, 0.999, n), np.exp(rng.uniform(np.log(1e5), np.log(1.4e10), n)),
            np.exp(rng.uniform(np.log(1e-13), np.log(1e-11), n)), 10 ** rng.uniform(7, 21, n))


def sample_pop(rng, n):
    return (rng.uniform(5, 80, n), rng.uniform(0, 0.99, n), 10 ** rng.uniform(5, 10, n), rng.uniform(0.3e-12, 1.5e-12, n), 10 ** rng.uniform(10.5, 19, n))


def shares(r):
    return {str(k): round(float(np.mean(r == k)), 4) for k in (0, 1, 3, 5)}


def check_equal(model, tab):
    rep = {}
    for name, fn, seed in (("broad", sample_broad, 81), ("population", sample_pop, 82)):
        rng = np.random.default_rng(seed)
        args = fn(rng, 200000)
        nd = 0
        out = []
        t0 = time.time()
        for i in range(0, 200000, 50000):
            o, d = both(model, tab, *[x[i:i + 50000] for x in args])
            out.append(o)
            nd += d
        c, r, lo, hi = (np.concatenate([o[k] for o in out]) for k in range(4))
        c0 = args[1]
        rep[name] = dict(n=200000, mismatches=nd, regime_share=shares(r), secs_both=round(time.time() - t0, 1))
        assert nd == 0, (name, nd)
        assert set(np.unique(r)) <= {0, 1, 3, 5}
        assert np.all(lo <= hi) and np.all((c >= lo) & (c <= hi)) and np.all(hi <= c0), "両端の順が崩れている"
        assert np.all((lo == c) & (hi == c) | np.isin(r, (3, 5))), "印 0・1 の両端が値と違う"
        assert np.all(c[r == 0] == c0[r == 0]), "印 0 が chi0 を返していない"
    # 速さ(単体版だけ)
    rng = np.random.default_rng(83)
    args = sample_pop(rng, 200000)
    t0 = time.time()
    model(*args)
    rep["secs_per_1e6_population"] = round((time.time() - t0) * 5, 1)
    return rep


def check_packing(model):
    if not os.path.exists(TAB):
        return "skipped (no merged table on this machine)"
    tab0 = R8.load_table(TAB)
    rng = np.random.default_rng(84)
    n = 300000
    M, c0, T, mu, f = (np.exp(rng.uniform(np.log(5), np.log(100), n)), rng.uniform(0, 0.99, n), np.exp(rng.uniform(np.log(1e6), np.log(1.4e10), n)),
                       np.exp(rng.uniform(np.log(0.2e-12), np.log(2e-12), n)), 10 ** rng.uniform(9, 20.5, n))
    a = sr.alpha_of(M, mu)
    m = np.flatnonzero((a >= R8.A_NODES[0]) & (a <= R8.A_NODES[-1]))
    c1 = np.empty(len(m)); v1 = np.empty(len(m), bool)
    for i in range(0, len(m), 20000):
        s = m[i:i + 20000]
        c1[i:i + 20000], v1[i:i + 20000], _, _, _ = R8.lookup8(tab0, T[s], a[s], c0[s], f[s], M[s], mu[s])
    cs, rs = model(M[m], c0[m], T[m], mu[m], f[m])
    v2 = np.isin(rs, (1, 5))
    d = np.abs(cs - c1)[v1 & v2]
    rep = dict(n=int(len(m)), validity_mismatch=int(np.sum(v1 != v2)), max_dchi=float(d.max()), q999_dchi=float(np.quantile(d, 0.999)),
               valid_share=round(float(v1.mean()), 4))
    assert rep["validity_mismatch"] == 0 and rep["max_dchi"] <= 0.005, rep
    return rep


def check_refs8(model, check=True):
    """check=False: 約束を越えても止めず、点ごとの最大の誤差 worst も返す(作り直した表の候補を調べる e32_rebuild.py 用)。"""
    path = os.path.join(HERE, "out", "work", "refs8_merged.npz")
    if not os.path.exists(path):
        return "skipped (no reference curves on this machine)"
    import e25_refs8 as E25
    import kinn
    z = np.load(path)
    TG, NG = E25.TG, E25.NG
    inT = (TG >= E25.T_LO) & (TG <= E25.T_HI)
    lt = np.log(TG)
    fixed = {}
    fp = os.path.join(HERE, "out", "work", "refs8_fixed_points.npz")
    if os.path.exists(fp):
        zf = np.load(fp)
        fixed = {int(p): (zf["chi"][i].astype(float), int(zf["n_valid"][i])) for i, p in enumerate(zf["pid"]) if int(zf["status"][i]) in (0, -1) and int(zf["n_valid"][i]) > 0}
    n = len(z["pid"])
    worst = np.full(n, -1.0)
    nage = {k: 0 for k in (0, 1, 3, 5)}
    ncmp = nbad = 0
    e5 = []
    for i in range(n):
        pid = int(z["pid"][i])
        ref, nv = (z["chi"][i].astype(float), int(z["n_valid"][i])) if pid not in fixed else fixed[pid]
        if (z["status"][i] == -9 and pid not in fixed) or nv == 0:
            continue
        c, r = model(np.full(NG, z["M"][i]), np.full(NG, z["chi0"][i]), TG, np.full(NG, z["mu"][i]), np.full(NG, z["f"][i]))
        okref = np.zeros(NG, bool)
        okref[:nv] = True
        okref &= lt <= lt[nv - 1] - np.log1p(DELTA)
        d = kinn._tol_dist(TG[:nv], c[:nv], ref[:nv], DELTA)
        base = okref[:nv] & inT[:nv]
        for k in nage:
            nage[k] += int(np.sum(base & (r[:nv] == k)))
        m = base & np.isin(r[:nv], (0, 1))
        if m.any():
            worst[i] = float(d[m].max())
            ncmp += int(m.sum())
            nbad += int(np.sum(d[m] > TOL))
        m5 = base & (r[:nv] == 5)
        if m5.any():
            e5.append(d[m5])
    e5 = np.concatenate(e5) if e5 else np.zeros(0)
    tot = sum(nage.values())
    bad = np.flatnonzero(worst > TOL)
    rep = dict(points=int(n), points_compared=int(np.sum(worst >= 0)), replaced_references=sorted(fixed), ages_compared=ncmp, ages_above_tol=nbad,
               points_above_tol=[dict(pid=int(z["pid"][i]), piece=int(z["piece"][i]), alpha=round(float(z["alpha"][i]), 4), max_err=round(float(worst[i]), 4)) for i in bad],
               max_err=float(worst.max()), regime_share_of_reference_ages={str(k): round(v / tot, 4) for k, v in nage.items()},
               flag5_ages=int(len(e5)), flag5_above_tol=int(np.sum(e5 > TOL)), flag5_max_err=float(e5.max()) if len(e5) else None)
    allowed = {3769, 4408} - set(fixed)          # 基準の側が誤りと分かっている点(解き直した曲線がないとき)
    known = np.isin(z["pid"], sorted(allowed))
    rep["known_wrong_references_not_replaced"] = sorted(allowed)
    rep["max_err_without_known_wrong_references"] = float(worst[~known].max())
    rep["q999_point_max"] = float(np.quantile(worst[(worst >= 0) & ~known], 0.999))
    if not check:
        return rep, worst
    assert all(b["pid"] in allowed for b in rep["points_above_tol"]), rep["points_above_tol"]
    assert rep["max_err_without_known_wrong_references"] <= TOL
    return rep


def check_direct(model, check=True):
    rows = []
    for mu, fn in ((0.75e-12, "e27_direct.json"), (0.40e-12, "e27_direct_half.json")):
        for q in json.load(open(os.path.join(HERE, "out", fn)))["points"]:
            nv = q["n_valid"]
            if not nv:
                continue
            T = np.array(q["ages_yr"][:nv])
            c, r = model(q["M"], q["chi0"], T, mu, 10.0 ** q["log10_f"])
            ref = np.array(q["chi"][:nv])
            ok = np.isin(r, (0, 1))
            rows.append(dict(gen=q["gen"], M=q["M"], chi0=q["chi0"], lf=q["log10_f"], mu=mu, ages=int(nv), ages_01=int(ok.sum()), ages_3=int((r == 3).sum()), ages_5=int((r == 5).sum()),
                             max_diff_01=float(np.abs(c - ref)[ok].max()) if ok.any() else None, max_diff_5=float(np.abs(c - ref)[r == 5].max()) if (r == 5).any() else None,
                             max_diff_upper_end_3=float(np.abs(c - ref)[r == 3].max()) if (r == 3).any() else None))
    d01 = [x["max_diff_01"] for x in rows if x["max_diff_01"] is not None]
    d5 = [x["max_diff_5"] for x in rows if x["max_diff_5"] is not None]
    rep = dict(points=len(rows), ages=sum(x["ages"] for x in rows), ages_01=sum(x["ages_01"] for x in rows), ages_3=sum(x["ages_3"] for x in rows),
               ages_5=sum(x["ages_5"] for x in rows), max_diff_01=max(d01), max_diff_5=max(d5) if d5 else None, rows=rows)
    assert not check or rep["max_diff_01"] <= 0.03, rep["max_diff_01"]
    return rep


def check_edges(model, tab):
    rep = {}
    m = strict(model)
    rng = np.random.default_rng(85)
    n = 20000
    M, c0, T, mu, f = sample_pop(rng, n)
    # T = 0 では chi0(印 0・1・5)。印 3 でも上の端は chi0
    c, r = m(M, c0, 0.0, mu, f)
    rep["T0_max_diff"] = float(np.max(np.abs(c - c0)))
    assert rep["T0_max_diff"] < 1e-12
    # f は表の範囲に止まる
    for flo, fhi in ((1e3, 1e8), (1e25, 10 ** 20.5)):
        ca, ra = m(M, c0, T, mu, flo)
        cb, rb = m(M, c0, T, mu, fhi)
        assert np.array_equal(ca, cb) and np.array_equal(ra, rb)
    # alpha > 0.5、chi0 > 0.995、M が 1--300 Msun の外
    c, r = m(100.0, 0.9, 1e9, 1e-11, 1e15)
    assert r == 3 and c == 0.9 and model.alpha(100.0, 1e-11) > 0.5
    c, r = m(30.0, 0.997, 1e9, 0.7e-12, 1e15)
    assert r == 3 and c == 0.997
    for Mx, mux in ((0.5, 4e-11), (400.0, 5e-14)):       # alpha は表の範囲の中、M だけ外
        assert 0.008 < model.alpha(Mx, mux) < 0.5
        c, r = m(Mx, 0.9, 1e8, mux, 1e15)
        assert r == 3 and c == 0.9
    # alpha < 0.008: 若ければ印 0、古くて 211 が育ちうるなら印 3。臨界以下なら印 0
    a = model.alpha(2.0, 5e-13)                          # 0.0075。211 が N0 M^2 e^-20 個に育つのに約 3e10 年かかる
    assert 0.007 < a < 0.008
    assert m(2.0, 0.5, 1e3, 5e-13, 1e16)[1] == 0 and m(2.0, 0.5, 1e9, 5e-13, 1e16)[1] == 0 and m(2.0, 0.5, 1e11, 5e-13, 1e16)[1] == 3
    assert m(2.0, 1e-3, 1e11, 5e-13, 1e16)[1] == 0      # 211 の臨界以下
    # 節のいちばん下より小さい alpha(433・544 から育つ BH)は印 0
    for mm in (3, 4):
        aa = 0.05
        c3, c2 = model.chic(aa, mm), model.chic(aa, mm - 1)
        Mq = aa / model.alpha(1.0, 1e-12)
        cq, rq = m(Mq, 0.5 * (c3 + c2), 1e9, 1e-12, 1e13)
        assert rq == 0 and cq == 0.5 * (c3 + c2)
    # 544 の臨界以下は印 0
    assert m(20.0, 0.5 * float(model.chic(model.alpha(20.0, 1e-12), 4)), 1e9, 1e-12, 1e13)[1] == 0
    # 範囲の外の入力
    bad = 0
    for args in ((30.0, 1.0, 1e9, 1e-12, 1e13), (-1.0, 0.5, 1e9, 1e-12, 1e13), (30.0, 0.5, -1.0, 1e-12, 1e13), (30.0, 0.5, 1e9, 0.0, 1e13), (30.0, 0.5, 1e9, 1e-12, 0.0),
                 (np.nan, 0.5, 1e9, 1e-12, 1e13)):
        try:
            model(*args)
        except ValueError:
            bad += 1
    assert bad == 6
    # pickle(中身は表の場所だけ)、スカラーの入力、分け方によらない
    m2 = pickle.loads(pickle.dumps(model))
    ca, ra = m(M[:500], c0[:500], T[:500], mu[:500], f[:500])
    cb, rb = m2(M[:500], c0[:500], T[:500], mu[:500], f[:500])
    call, rall = m(M, c0, T, mu, f)
    assert np.array_equal(ca, cb) and np.array_equal(ra, rb) and np.array_equal(ca, call[:500]) and np.array_equal(ra, rall[:500])
    cs_, rs_ = m(float(M[0]), float(c0[0]), float(T[0]), float(mu[0]), float(f[0]))
    assert np.ndim(cs_) == 0 and cs_ == call[0] and rs_ == rall[0]
    # プロジェクト版でも同じ端の入力
    (c, r, lo, hi), nd = both(model, tab, np.array([100.0, 30.0, 0.5, 2.0, 2.0]), np.array([0.9, 0.997, 0.9, 0.5, 0.5]), np.array([1e9, 1e9, 1e8, 1e3, 1e11]),
                              np.array([1e-11, 0.7e-12, 4e-11, 5e-13, 5e-13]), np.array([1e15, 1e15, 1e15, 1e16, 1e16]))
    assert nd == 0
    rep["edge_cases"] = "ok"
    return rep


def check_small_alpha():
    a = np.geomspace(0.004, 0.008, 9)
    out = []
    for chi in (0.1, 0.5, 0.9):
        ana = chisr8.g211(a, np.full(len(a), chi))
        mp = np.array([sr.gamma_mp_over_mu(float(x), chi, 2, 1, 1, sr.NORM_N) for x in a])     # 占有数の率(振幅の率の 2 倍)
        out.append(float(np.max(np.abs(ana / mp - 1))))
    rep = dict(max_rel_diff_analytic_vs_multiprecision=max(out))
    assert rep["max_rel_diff_analytic_vs_multiprecision"] < 0.05, rep
    return rep


def write_selftest(model, n=5000):
    rng = np.random.default_rng(86)
    parts = [sample_broad(rng, 2500), sample_pop(rng, 1500),
             (rng.uniform(15, 45, 1000), rng.uniform(0.6, 0.95, 1000), 10 ** rng.uniform(6, 10, 1000), rng.uniform(0.3e-12, 0.9e-12, 1000), 10 ** rng.uniform(11, 14.5, 1000))]
    M, c0, T, mu, f = (np.concatenate([p[k] for p in parts]) for k in range(5))
    chi, reg = strict(model)(M, c0, T, mu, f)
    lo, hi, _ = strict(model.bounds)(M, c0, T, mu, f)
    path = os.path.join(PKG, "selftest.npz")
    new = dict(M=M, chi0=c0, T=T, mu=mu, f=f, chi=chi, regime=reg, lo=lo, hi=hi)
    if os.path.exists(path):
        with np.load(path) as z:
            if set(z.files) == set(new) and all(np.array_equal(z[k], new[k]) for k in new):
                return dict(n=len(M), regime_share=shares(reg), file="unchanged")
    np.savez_compressed(path, **new)
    return dict(n=len(M), regime_share=shares(reg), file="written")


def main():
    # share/chi_sr8 は 2026-12-19 から、公開コードで作り直した表の版(E85。e85_export.py・e85_selftest.py が作る)。
    # このスクリプトは 11 月 29 日の版(out/reftab8.npz から)を書き出すので、そのまま流すと新しい版を上書きする。
    if os.path.exists(PATH):
        with np.load(PATH) as z:
            if "EARLY5" in z.files and os.environ.get("EXPORT_CHISR8_OVERWRITE") != "1":
                sys.exit("share/chi_sr8 には E85 の版がある。上書きするなら EXPORT_CHISR8_OVERWRITE=1 を付ける(ふつうは e85_export.py を使う)")
    t0 = time.time()
    rep = {"tables": write_tables(), "table_file_MB": round(os.path.getsize(PATH) / 1e6, 2)}
    from chi_sr8 import ChiSR8
    t1 = time.time()
    model = ChiSR8(PATH)
    rep["load_secs"] = round(time.time() - t1, 2)
    with np.load(PATH) as z:
        tab = chisr8.unpack(z)
    rep["equal"] = check_equal(model, tab)
    print("1. equal:", json.dumps(rep["equal"]), flush=True)
    rep["packing"] = check_packing(model)
    print("2. packing:", json.dumps(rep["packing"]), flush=True)
    rep["edges"] = check_edges(model, tab)
    print("5. edges:", json.dumps(rep["edges"]), flush=True)
    rep["small_alpha"] = check_small_alpha()
    print("6. small alpha:", json.dumps(rep["small_alpha"]), flush=True)
    rep["direct"] = check_direct(model)
    print("4. direct:", json.dumps({k: v for k, v in rep["direct"].items() if k != "rows"}), flush=True)
    rep["refs8"] = check_refs8(model)
    print("3. refs8:", json.dumps(rep["refs8"]), flush=True)
    rep["selftest"] = write_selftest(model)
    print("selftest:", json.dumps(rep["selftest"]), flush=True)
    rep["secs"] = round(time.time() - t0, 1)
    with open(os.path.join(HERE, "out", "export_chisr8.json"), "w") as fo:
        json.dump(rep, fo, indent=1)
    print("done in %.0f s" % rep["secs"])


if __name__ == "__main__":
    main()
