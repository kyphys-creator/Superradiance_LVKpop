"""E32 のつづき: 766・988 つきの運動論(印 108・110)で節を作り直す(2026-11-29、ユーザー決定「作り直す」)。

節の一覧は reftab8.plan_rebuild(止まった節 21,845 + 値が変わる範囲 alpha >= 0.2・log10 f >= 15 の止まっていない節 45,691)。
解くのは Hoffman2(送る一式は out/work/e32_send: コード・入力・節の一覧・e32_array.sh。結果に、解いたコードの sha256 が残る)。
このファイルは、節を解くコード(kinn・reftab8・e32_trunc など)を変えずに、作り直しの確かめをする。

  python3 e32_rebuild.py h2test     本番と同じ並べ方(1 本 32 コア)の試しを、手元の同じ節の結果と比べる(時間の比、答えの差、メモリ)
  python3 e32_rebuild.py count      本番の結果と、束ね直した表を数える(解けた節、前の解を残した節、表の節の状態の前後、束ねの確かめ)
  python3 e32_rebuild.py change     作り直した節ごとに、前の表の節の曲線と新しい曲線を比べる(約束の物差し: 時刻のずれ 2% を許した |dchi|)
  python3 e32_rebuild.py lookup     表から引いた値(単体版と同じ引き方)を、前の表と新しい表で比べる(有効な点の割合、値の差)
  python3 e32_rebuild.py check      新しい表を単体版の形に詰めて、export_chisr8.py の確かめを回す(share/chi_sr8 は書き換えない)
  python3 e32_rebuild.py refs_new [並列の数]   照合の点の見本を新しい運動論(印 108・110)で直接解いて、新しい表・前の表と比べる
  python3 e32_rebuild.py refs_new_all [並列の数]   同じことを、照合の点の区分 0・-1・-2 の全部で(解いた点は使い回す)
  python3 e32_rebuild.py refs_p1 [並列の数]    211 から育つ BH(区分 1)の見本 119 点を直接解いて、新しい表・前の表と比べる
  python3 e32_rebuild.py wm                    E33 の見本の 48 節で、束ね直した表の節(本番の解)を公開コードの解(N_max = 8・7、絞った解)と比べる
  python3 e32_rebuild.py band [並列の数]       範囲のすぐ下の、作り直さなかった節 160 個を新しい系(印 108)で解いて、表の節の曲線と比べる
  python3 e32_rebuild.py bandmap [並列の数]    同じ比べを、alpha >= 0.2 の f の行ごと(1e13--10^14.75 GeV)・区分ごとの見本で(どこまで解が変わるか)

入力(git に入れない): out/work/e32_h2test/t110・t108(Hoffman2 の試しの結果とログ)、local_t110・local_t108(手元の同じ節)。
  本番: out/work/h2_e32b108・h2_e32b110(Hoffman2 の結果とログ)、前の表 out/work/reftab8_d18_20261128.npz(D18、2026-11-28 に
  束ねた表の写し)、新しい表 out/work/reftab8_e32_20261130.npz(reftab8.py merge で束ね直したもの。束ね方は SESSION.md)。
出力: out/e32_rebuild.json、節ごとの差 out/work/e32_change.npz(git に入れない)。"""
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out")
import reftab8 as R  # noqa: E402

TEST_CAP = 100000                       # 試しの上限(呼び出しの回数。本番は 1e6)
OLD = os.path.join(OUT, "work", "reftab8_d18_20261128.npz")     # 作り直す前の表
NEW = os.path.join(OUT, "work", "reftab8_e32_20261130.npz")     # 束ね直した表
H2 = {108: os.path.join(OUT, "work", "h2_e32b108"), 110: os.path.join(OUT, "work", "h2_e32b110")}
TAU_USE, DT_REL, TOL = 0.13, 0.02, 0.03   # 表が使える mu T の上限(eV yr)、約束の物差し(時刻のずれ 2%、|dchi| <= 0.03)
T_USE = (1e5, 1.4e10)                   # 単体版の約束の年齢の範囲(yr。chisr.py、E18)


def save_part(key, val):
    path = os.path.join(OUT, "e32_rebuild.json")
    d = json.load(open(path)) if os.path.exists(path) else {}
    d[key] = val
    json.dump(d, open(path, "w"), indent=1, default=float)


def part_h2test():
    W = os.path.join(OUT, "work", "e32_h2test")
    out = {}
    for lev in (110, 108):
        a = R._unpack(os.path.join(W, f"local_t{lev}", "build8_00001.npz"))
        b = R._unpack(os.path.join(W, f"t{lev}", "build8_00001.npz"))
        assert set(a) == set(b)
        keys = sorted(a)
        assert all(a[k]["cap"] == TEST_CAP and b[k]["cap"] == TEST_CAP for k in keys)
        sa, sb = np.array([a[k]["secs"] for k in keys]), np.array([b[k]["secs"] for k in keys])
        st_a, st_b = np.array([a[k]["status"] for k in keys]), np.array([b[k]["status"] for k in keys])
        tv_a, tv_b = np.array([a[k]["tau_valid"] for k in keys]), np.array([b[k]["tau_valid"] for k in keys])
        both = (st_a == 0) & (st_b == 0)
        dlt, nan_diff = [], 0                              # 準位(ln 年齢)の差。届かない準位(NaN)の並びが同じかも数える
        for k, ok in zip(keys, both):
            if ok:
                fa, fb = np.isfinite(a[k]["LT"]), np.isfinite(b[k]["LT"])
                nan_diff += int(not np.array_equal(fa, fb))
                dlt.append(float(np.max(np.abs(a[k]["LT"][fa & fb] - b[k]["LT"][fa & fb]))) if (fa & fb).any() else 0.0)
        dlt = np.array(dlt)
        differ = [dict(key=list(k), status_local=int(a[k]["status"]), status_h2=int(b[k]["status"]), tau_valid_local=a[k]["tau_valid"],
                       tau_valid_h2=b[k]["tau_valid"]) for k in keys if a[k]["status"] != b[k]["status"]]
        nfa = sum(x["nfev"] for k in keys for x in a[k]["runs"])
        nfb = sum(x["nfev"] for k in keys for x in b[k]["runs"])
        log = "".join(open(f, errors="replace").read() for f in sorted(glob.glob(os.path.join(W, f"t{lev}", "log", "*.out"))))
        cpu = re.search(r"on (\S+) \((.*?)\) cpus (\d+)", log)
        rss = [float(x) for x in re.findall(r"RSS now ([0-9.]+) GB", log)]
        out[str(lev)] = dict(nodes=len(keys), cap=TEST_CAP, host=cpu.group(1), cpu=cpu.group(2), workers=int(cpu.group(3)),
                             secs_local=float(sa.sum()), secs_h2=float(sb.sum()), ratio_of_sums=float(sb.sum() / sa.sum()),
                             ratio_median=float(np.median(sb / sa)), ms_per_call_local=float(1e3 * sa.sum() / nfa),
                             ms_per_call_h2=float(1e3 * sb.sum() / nfb), status_local=np.bincount(st_a, minlength=3).tolist(),
                             status_h2=np.bincount(st_b, minlength=3).tolist(), same_status=int((st_a == st_b).sum()),
                             same_tau_valid=int((tv_a == tv_b).sum()), both_full=int(both.sum()),
                             max_abs_dLT_both_full=float(dlt.max()) if len(dlt) else None, nan_pattern_differs=nan_diff,
                             status_differs=differ,
                             rss_sum_gb_max=max(rss) if rss else None)
    save_part("h2test", out)
    print(json.dumps(out, indent=1))


# ---------- 本番の結果と、束ね直した表 ----------
def _results(lev):
    """Hoffman2 の本番の結果(印 lev)を、節の順に並べた配列で返す。"""
    fs = sorted(glob.glob(os.path.join(H2[lev], "build8_0*.npz")))
    zs = [R._read_npz(f) for f in fs]
    cat = {k: np.concatenate([z[k] for z in zs]) for k in ("key", "LT", "RZ", "status", "tau_valid", "secs", "nfev", "reason", "levels_node")}
    cat["codes"] = sorted({str(z["code"]) for z in zs})
    cat["caps"] = sorted({int(z["cap"]) for z in zs})
    cat["hosts"] = sorted({str(z["host"]) for z in zs})
    cat["files"] = len(fs)
    return cat


def _at(z, name, key):
    """表 z の配列 name_<区分> を、節の一覧 key (n, 5) の所で引く。"""
    out = None
    for p in R.PIECES:
        m = key[:, 0] == p
        if not m.any():
            continue
        v = z[f"{name}_{R.PIECE_TAG[p]}"][key[m, 1], key[m, 2], key[m, 3], key[m, 4]]
        if out is None:
            out = np.zeros((len(key),) + v.shape[1:], v.dtype)
        out[m] = v
    return out


def _in_region(key):
    return (R.A_NODES[key[:, 1]] >= R.REGION_A_MIN) & (R.LF_NODES[key[:, 3]] >= R.REGION_LF_MIN)


def _same(a, b):
    return bool(np.array_equal(a, b, equal_nan=a.dtype.kind == "f"))


def part_count():
    """本番の結果を数え、束ね直した表が決まりどおりに出来ているかを確かめる。"""
    zo, zn = np.load(OLD), np.load(NEW)
    out = dict(old=os.path.basename(OLD), new=os.path.basename(NEW), sources=json.loads(str(zn["sources"])),
               new_provenance={k: json.loads(str(zn["provenance"]))[k] for k in ("commit", "dirty")})
    rebuilt = {p: np.zeros(zo[f"status_{R.PIECE_TAG[p]}"].shape, bool) for p in R.PIECES}
    jobs, cats = {}, {}
    for lev in (108, 110):
        r = _results(lev)
        key, st, tv, secs = r["key"], r["status"], r["tau_valid"], r["secs"]
        assert len({tuple(k) for k in key}) == len(key) and np.all(r["levels_node"] == lev)
        plan = np.load(os.path.join(H2[lev], "build8_nodes.npy"))
        assert {tuple(k) for k in plan} == {tuple(k) for k in key}, "解いた節が一覧と違う"
        assert r["codes"] == [json.dumps(R.code_hashes(lev))], "結果に残った sha256 が手元のコードと違う"
        log = "".join(open(f, errors="replace").read() for f in sorted(glob.glob(os.path.join(H2[lev], "log", "*.out"))))
        st_o, tv_o = _at(zo, "status", key), _at(zo, "tau_valid", key)
        st_n, tv_n, lv_n = _at(zn, "status", key), _at(zn, "tau_valid", key), _at(zn, "levels", key)
        tv32 = tv.astype(np.float32)
        use = (st == 0) | ((st_o != 0) & (st == 1) & (tv32 > tv_o))       # merge_build の longer_from の決まり
        # 束ねた表が決まりどおりか: 使った節は結果と同じ、残した節は前の表と同じ
        assert np.array_equal(lv_n >= 100, use) and np.array_equal(lv_n[use], np.full(use.sum(), lev))
        assert np.array_equal(st_n, np.where(use, st, st_o)) and np.array_equal(tv_n, np.where(use, tv32, tv_o))
        for nm in ("LT", "RZ"):
            vn, vo = _at(zn, nm, key), _at(zo, nm, key)
            assert _same(vn[use], r[nm][use]) and _same(vn[~use], vo[~use]), nm
        assert np.array_equal(_at(zn, "levels", key)[~use], _at(zo, "levels", key)[~use])
        for p in R.PIECES:
            m = key[:, 0] == p
            rebuilt[p][key[m, 1], key[m, 2], key[m, 3], key[m, 4]] = True
        src = [x for x in out["sources"] if x["dir"] == os.path.basename(H2[lev])][0]
        assert src["replaced"] == int(use.sum()) and src["kept_old"] == int((~use).sum())
        jobs[str(lev)] = dict(nodes=len(key), files=r["files"], cap=r["caps"], hosts=len(r["hosts"]), tasks_ended=len(re.findall(r"=== end .* exit 0", log)),
                              sigterm=len(re.findall("SIGTERM", log)), traceback=len(re.findall("Traceback", log)),
                              status=np.bincount(st, minlength=3).tolist(), reason_partial={str(k): int(((st == 1) & (r["reason"] == k)).sum()) for k in np.unique(r["reason"][st == 1])},
                              core_hours=float(secs.sum() / 3600), secs_median=float(np.median(secs)), secs_max=float(secs.max()),
                              used=int(use.sum()), kept_old=int((~use).sum()), code=json.loads(r["codes"][0]))
        reg = _in_region(key)
        for name, m in (("stalled", st_o == 1), ("region", st_o == 0)):
            c = cats.setdefault(name, {})
            assert name == "stalled" or reg[m].all()
            row = dict(nodes=int(m.sum()), in_region=int((m & reg).sum()), new_full=int((m & (st == 0)).sum()), new_partial_longer=int((m & (st == 1) & use).sum()),
                       new_partial_kept_old=int((m & ~use).sum()), reach_0p13_old=int((m & (tv_o >= TAU_USE)).sum()), reach_0p13_new_table=int((m & (tv_n >= TAU_USE)).sum()),
                       reach_0p13_new_solver_alone=int((m & (tv >= TAU_USE)).sum()),
                       by_piece={str(p): dict(nodes=int((m & (key[:, 0] == p)).sum()), new_full=int((m & (key[:, 0] == p) & (st == 0)).sum()),
                                              kept_old=int((m & (key[:, 0] == p) & ~use).sum()), reach_0p13_old=int((m & (key[:, 0] == p) & (tv_o >= TAU_USE)).sum()),
                                              reach_0p13_new_table=int((m & (key[:, 0] == p) & (tv_n >= TAU_USE)).sum())) for p in R.PIECES if (m & (key[:, 0] == p)).any()})
            if name == "stalled":                              # まだ途中までの節(新しい表で status 1)がどこにあるか
                rem = m & (st_n == 1)
                row["still_partial"] = int(rem.sum())
                row["still_partial_below_0p13"] = int((rem & (tv_n < TAU_USE)).sum())
                if rem.any():
                    a, lf = R.A_NODES[key[rem, 1]], R.LF_NODES[key[rem, 3]]
                    row["still_partial_where"] = dict(alpha=[float(a.min()), float(a.max())], log10_f=[float(lf.min()), float(lf.max())],
                                                      pieces={str(p): int((key[rem, 0] == p).sum()) for p in R.PIECES if (key[rem, 0] == p).any()},
                                                      by_alpha={f"{x:.4f}": int((a == x).sum()) for x in np.unique(a)},
                                                      by_log10_f={f"{x:.2f}": int((lf == x).sum()) for x in np.unique(lf)},
                                                      M={str(int(R.M_NODES[i])): int((key[rem, 4] == i).sum()) for i in (0, 1)},
                                                      tau_valid_quantiles=[float(x) for x in np.quantile(tv_n[rem], [0, 0.25, 0.5, 0.75, 1])])
            c[str(lev)] = row
    for name, c in cats.items():                               # 二つの印の合計
        tot = {k: int(sum(c[l][k] for l in c)) for k in c["108"] if isinstance(c["108"][k], int)}
        c["total"] = tot
    out["jobs"], out["categories"] = jobs, cats
    # 作り直さなかった節は、前の表とビット単位で同じか(KI・KS は隣の節に依るので比べない)
    untouched = {}
    for p in R.PIECES:
        tg = R.PIECE_TAG[p]
        m = ~rebuilt[p]
        untouched[tg] = dict(nodes=int(m.sum()), rebuilt=int(rebuilt[p].sum()),
                             identical=all(_same(zo[f"{nm}_{tg}"][m], zn[f"{nm}_{tg}"][m]) for nm in ("LT", "RZ", "status", "tau_valid", "levels", "secs", "nfev")))
        assert untouched[tg]["identical"]
    out["untouched_nodes_identical"] = untouched
    # 表の節の状態の前後
    tab = {}
    for nm, z in (("old", zo), ("new", zn)):
        t = {}
        for p in R.PIECES:
            tg = R.PIECE_TAG[p]
            st, tv, lv = z[f"status_{tg}"], z[f"tau_valid_{tg}"], z[f"levels_{tg}"]
            sol = st >= 0
            reg = np.broadcast_to((R.A_NODES[:, None, None, None] >= R.REGION_A_MIN) & (R.LF_NODES[None, None, :, None] >= R.REGION_LF_MIN), st.shape)
            t[tg] = dict(solved=int(sol.sum()), full=int((st == 0).sum()), partial=int((st == 1).sum()), failed=int((st == 2).sum()),
                         partial_reach_0p13=int(((st == 1) & (tv >= TAU_USE)).sum()), below_0p13=int((sol & (st != 0) & (tv < TAU_USE)).sum()),
                         levels={str(int(k)): int((lv[sol] == k).sum()) for k in np.unique(lv[sol])}, in_region=int((sol & reg).sum()),
                         in_region_levels={str(int(k)): int((lv[sol & reg] == k).sum()) for k in np.unique(lv[sol & reg])})
        t["total"] = {k: int(sum(t[tg][k] for tg in R.PIECE_TAG.values())) for k in ("solved", "full", "partial", "failed", "partial_reach_0p13", "below_0p13", "in_region")}
        for kk in ("levels", "in_region_levels"):
            keys = sorted({k for tg in R.PIECE_TAG.values() for k in t[tg][kk]}, key=int)
            t["total"][kk] = {k: int(sum(t[tg][kk].get(k, 0) for tg in R.PIECE_TAG.values())) for k in keys}
        tab[nm] = t
    out["table"] = tab
    save_part("count", out)
    print(json.dumps({k: v for k, v in out.items() if k != "sources"}, indent=1))


def _node_chi(z, key, tau):
    """表 z の節 key (n, 5) の曲線 chi(tau)(節そのものの値。reftab8._corner_b で準位から戻す)。返り値 (n, len(tau))。"""
    out = np.empty((len(key), len(tau)))
    lq1 = np.log10(tau)
    for p in R.PIECES:
        m = np.flatnonzero(key[:, 0] == p)
        if not len(m):
            continue
        tg = R.PIECE_TAG[p]
        LT, RZ = z[f"LT_{tg}"], z[f"RZ_{tg}"]
        for i in range(0, len(m), 300):
            k = key[m[i:i + 300]]
            n, nt = len(k), len(tau)
            rep = lambda v: np.repeat(v, nt)                   # noqa: E731
            a = R.A_NODES[k[:, 1]]
            cs = tuple(rep(np.asarray(c, float)) for c in R.crit(a))
            sig = rep(R.S_NODES[p][k[:, 2]])
            # M の節は 2 つ。_corner_b は il と il + 1 を混ぜるので、il = 0 にして重み tl = 0・1 で節を選ぶ
            b, _ = R._corner_b(LT, RZ, rep(k[:, 1]), rep(k[:, 2]), rep(k[:, 3]), np.zeros(n * nt, int), rep(k[:, 4].astype(float)), np.tile(lq1, n))
            out[m[i:i + 300]] = np.asarray(R.chi_of_w(R.w_of_b(b, p, sig), cs), float).reshape(n, nt)
    return out


def part_change(batch=2000):
    """作り直して新しい解に替えた節で、前の表の節の曲線と新しい曲線を比べる(時刻のずれ 2% を許した |dchi| の最大)。
    比べる範囲: mu T <= 0.13 で、両方の解が有効な年齢まで。前の解が途中までだった節(止まった節)は、前の表が実際に引かれた
    範囲(有効な年齢の 1/10 まで。lookup8 の margin)と、有効な年齢の半分までの二通り。"""
    import kinn
    import sr
    import chisr8
    zo, zn = np.load(OLD), np.load(NEW)
    key = np.concatenate([np.load(os.path.join(H2[lev], "build8_nodes.npy")) for lev in (108, 110)])
    st_o, tv_o, lv_o = _at(zo, "status", key), _at(zo, "tau_valid", key).astype(float), _at(zo, "levels", key)
    st_n, tv_n, lv_n = _at(zn, "status", key), _at(zn, "tau_valid", key).astype(float), _at(zn, "levels", key)
    use = lv_n >= 100
    key, st_o, tv_o, lv_o, st_n, tv_n, lv_n = (x[use] for x in (key, st_o, tv_o, lv_o, st_n, tv_n, lv_n))
    tau = R.TAU_GRID[::2]
    tau = tau[(tau >= 1e-14) & (tau <= TAU_USE)]
    a, M = R.A_NODES[key[:, 1]], R.M_NODES[key[:, 4]]
    mu = a / sr.alpha_of(M, 1.0)
    n = len(key)
    d13 = np.full(n, np.nan); t13 = np.full(n, np.nan); duse = np.full(n, np.nan); dserved = np.full(n, np.nan); dhalf = np.full(n, np.nan)
    cend_o = np.full(n, np.nan); cend_n = np.full(n, np.nan)
    for i in range(0, n, batch):
        sl = slice(i, i + batch)
        co, cn = _node_chi(zo, key[sl], tau), _node_chi(zn, key[sl], tau)
        for j in range(co.shape[0]):
            q = i + j
            lim = min(tv_o[q] if st_o[q] else np.inf, tv_n[q] if st_n[q] else np.inf)        # 両方が有効な年齢
            m = tau <= lim
            if m.sum() < 2:
                continue
            d = kinn._tol_dist(tau[m], co[j, m], cn[j, m], DT_REL)
            tt = tau[m]
            if st_o[q] == 0:
                d13[q], t13[q] = float(d.max()), float(tt[np.argmax(d)])
                cend_o[q], cend_n[q] = co[j, m][-1], cn[j, m][-1]
                u = (tt >= mu[q] * T_USE[0]) & (tt <= mu[q] * T_USE[1])
                if u.any():
                    duse[q] = float(d[u].max())
            else:
                u = tt <= tv_o[q] / chisr8.MARGIN
                if u.any():
                    dserved[q] = float(d[u].max())
                u = tt <= 0.5 * tv_o[q]
                if u.any():
                    dhalf[q] = float(d[u].max())
        print(f"{min(i + batch, n)}/{n}", flush=True)
    np.savez_compressed(os.path.join(OUT, "work", "e32_change.npz"), key=key, status_old=st_o, tau_valid_old=tv_o, levels_old=lv_o, status_new=st_n, tau_valid_new=tv_n,
                        levels_new=lv_n, d13=d13, tau_at_max=t13, d_use=duse, d_served=dserved, d_half=dhalf, chi_end_old=cend_o, chi_end_new=cend_n)
    part_change_summary()


def _dist_summary(x):
    x = x[np.isfinite(x)]
    if not len(x):
        return dict(n=0)
    return dict(n=int(len(x)), within_0p01=int((x <= 0.01).sum()), within_0p03=int((x <= TOL).sum()), above_0p03=int((x > TOL).sum()), above_0p1=int((x > 0.1).sum()),
                above_0p2=int((x > 0.2).sum()), median=float(np.median(x)), q99=float(np.quantile(x, 0.99)), max=float(x.max()))


def part_change_summary():
    z = np.load(os.path.join(OUT, "work", "e32_change.npz"))
    key, st_o = z["key"], z["status_old"]
    reg = _in_region(key)
    a, lf = R.A_NODES[key[:, 1]], R.LF_NODES[key[:, 3]]
    out = dict(nodes_compared=int(len(key)), tau_grid="TAU_GRID[::2], 1e-14 <= tau <= 0.13", dt_rel=DT_REL)
    # 値が変わる範囲の、止まっていなかった節(前も新しい解も全年齢)
    m = st_o == 0
    assert reg[m].all()
    r = dict(all=_dist_summary(z["d13"][m]), use_range_of_ages=_dist_summary(z["d_use"][m]),
             by_piece={str(p): _dist_summary(z["d13"][m & (key[:, 0] == p)]) for p in R.PIECES},
             by_levels={str(l): _dist_summary(z["d13"][m & (z["levels_new"] == l)]) for l in (108, 110)},
             by_M={str(int(R.M_NODES[i])): _dist_summary(z["d13"][m & (key[:, 4] == i)]) for i in (0, 1)})
    ia = np.unique(key[m, 1]); kf = np.unique(key[m, 3])
    frac = np.full((len(ia), len(kf)), np.nan); mx = np.full((len(ia), len(kf)), np.nan); cnt = np.zeros((len(ia), len(kf)), int)
    for i, x in enumerate(ia):
        for j, y in enumerate(kf):
            q = m & (key[:, 1] == x) & (key[:, 3] == y)
            if q.any():
                frac[i, j], mx[i, j], cnt[i, j] = float((z["d13"][q] > TOL).mean()), float(z["d13"][q].max()), int(q.sum())
    r["map"] = dict(alpha=[float(R.A_NODES[x]) for x in ia], log10_f=[float(R.LF_NODES[y]) for y in kf], nodes=cnt.tolist(),
                    share_above_0p03=np.round(frac, 4).tolist(), max=np.round(mx, 4).tolist())
    r["by_alpha"] = {f"{R.A_NODES[x]:.4f}": dict(n=int((m & (key[:, 1] == x)).sum()), share_above_0p03=float((z["d13"][m & (key[:, 1] == x)] > TOL).mean()),
                                                 max=float(z["d13"][m & (key[:, 1] == x)].max())) for x in ia}
    r["by_log10_f"] = {f"{R.LF_NODES[y]:.2f}": dict(n=int((m & (key[:, 3] == y)).sum()), share_above_0p03=float((z["d13"][m & (key[:, 3] == y)] > TOL).mean()),
                                                    max=float(z["d13"][m & (key[:, 3] == y)].max())) for y in kf}
    w = np.flatnonzero(m)[np.argsort(-z["d13"][m])[:10]]
    r["largest"] = [dict(key=key[i].tolist(), alpha=float(a[i]), log10_f=float(lf[i]), M=float(R.M_NODES[key[i, 4]]), d=float(z["d13"][i]), tau_at_max=float(z["tau_at_max"][i]),
                         chi_end_old=float(z["chi_end_old"][i]), chi_end_new=float(z["chi_end_new"][i])) for i in w]
    out["region_full_nodes"] = r
    # 止まった節(前の解は途中まで)。前の表が引かれていた範囲(有効な年齢の 1/10 まで)と、有効な年齢の半分まで
    s = st_o == 1
    out["stalled_nodes"] = {nm: dict(served_old_range=_dist_summary(z["d_served"][q]), half_old_range=_dist_summary(z["d_half"][q]),
                                     by_piece_served={str(p): _dist_summary(z["d_served"][q & (key[:, 0] == p)]) for p in R.PIECES if (q & (key[:, 0] == p)).any()})
                            for nm, q in (("in_region", s & reg), ("outside_region", s & ~reg))}
    so = s & ~reg & np.isfinite(z["d_served"])
    w = np.flatnonzero(so)[np.argsort(-z["d_served"][so])[:10]]
    out["stalled_nodes"]["outside_region"]["largest_served"] = [dict(key=key[i].tolist(), alpha=float(a[i]), log10_f=float(lf[i]), M=float(R.M_NODES[key[i, 4]]),
                                                                    d=float(z["d_served"][i]), tau_valid_old=float(z["tau_valid_old"][i]), levels_old=int(z["levels_old"][i])) for i in w]
    q = so & (z["d_served"] > TOL)
    out["stalled_nodes"]["outside_region"]["above_0p03_where"] = dict(
        by_alpha={f"{x:.4f}": int((a[q] == x).sum()) for x in np.unique(a[q])}, by_log10_f={f"{x:.2f}": int((lf[q] == x).sum()) for x in np.unique(lf[q])},
        pieces={str(p): int((key[q, 0] == p).sum()) for p in R.PIECES if (key[q, 0] == p).any()})
    save_part("change", out)
    print(json.dumps({k: v for k, v in out.items()}, indent=1)[:200])


# ---------- 単体版と同じ引き方で、前の表と新しい表を比べる ----------
CAND = os.path.join(OUT, "work", "e32_cand")                    # 新しい表を単体版の形に詰めたもの(候補。share/chi_sr8 は書き換えない)
PKG = os.path.join(HERE, "..", "..", "share", "chi_sr8")


def _models():
    """(前の表の単体版, 新しい表の単体版, 新しい表を詰めた配列の場所)。前の表は share/chi_sr8 の表で、OLD を詰めたものと同じことを確かめる。"""
    sys.path.insert(0, PKG)
    import chisr8
    from chi_sr8 import ChiSR8
    os.makedirs(CAND, exist_ok=True)
    path = os.path.join(CAND, "chi_sr8_tables.npz")
    if not os.path.exists(path) or os.path.getmtime(path) < os.path.getmtime(NEW):
        np.savez_compressed(path, **chisr8.pack(NEW))
    old_path = os.path.join(PKG, "chi_sr8_tables.npz")
    stamp = os.path.join(CAND, "old_tables_checked.json")
    if not os.path.exists(stamp):
        arrs = chisr8.pack(OLD)
        with np.load(old_path) as z:
            diff = sorted(k for k in arrs if k != "provenance" and not np.array_equal(np.asarray(z[k]), np.asarray(arrs[k]), equal_nan=(np.asarray(arrs[k]).dtype.kind == "f")))
            assert set(z.files) == set(arrs) and not diff, diff
        json.dump(dict(share_tables_equal_packed_old_table=True), open(stamp, "w"))
    return ChiSR8(old_path), ChiSR8(path), path


def part_lookup():
    """無作為な点で、前の表と新しい表の単体版を比べる(export_chisr8.py と同じ標本の作り方。広い範囲と、集団らしい範囲)。
    値の差は時刻のずれを許さない |dchi|(約束の物差しより厳しい)。"""
    import export_chisr8 as X
    import sr
    mo, mn, _ = _models()
    out = {}
    for name, fn, seed in (("broad", X.sample_broad, 81), ("population", X.sample_pop, 82)):
        args = fn(np.random.default_rng(seed), 200000)
        M, c0, T, mu, f = args
        co, ro = mo(*args)
        cn, rn = mn(*args)
        a = sr.alpha_of(M, mu)
        reg = (a >= R.REGION_A_MIN) & (f >= 10.0 ** R.REGION_LF_MIN)
        row = dict(n=len(M), in_region_share=float(reg.mean()))
        for nm, m in (("all", np.ones(len(M), bool)), ("in_region", reg), ("outside_region", ~reg)):
            both = m & np.isin(ro, (0, 1)) & np.isin(rn, (0, 1))
            d = np.abs(cn - co)[both]
            row[nm] = dict(n=int(m.sum()), regime_share_old={str(k): round(float(np.mean(ro[m] == k)), 4) for k in (0, 1, 3, 5)},
                           regime_share_new={str(k): round(float(np.mean(rn[m] == k)), 4) for k in (0, 1, 3, 5)},
                           moved={f"{i}->{j}": int((m & (ro == i) & (rn == j)).sum()) for i in (0, 1, 3, 5) for j in (0, 1, 3, 5) if i != j and (m & (ro == i) & (rn == j)).any()},
                           both_01=int(both.sum()), dchi_above_0p01=int((d > 0.01).sum()), dchi_above_0p03=int((d > TOL).sum()), dchi_above_0p1=int((d > 0.1).sum()),
                           dchi_max=float(d.max()) if len(d) else None)
        out[name] = row
    # 範囲のすぐ外をねらった標本: 止まった節の前の値が、有効な年齢の 1/10 までの中で新しい解と食い違った所(part_change)を、引いた値で見る
    rng = np.random.default_rng(87)
    n = 400000
    M = np.exp(rng.uniform(np.log(5), np.log(100), n))
    a = rng.uniform(0.14, 0.5, n)
    mu = a / sr.alpha_of(M, 1.0)
    c0, T, lf = rng.uniform(0, 0.99, n), np.exp(rng.uniform(np.log(1e5), np.log(1.4e10), n)), rng.uniform(13.0, 15.75, n)
    keep = mu * T <= TAU_USE
    M, a, mu, c0, T, lf = (x[keep] for x in (M, a, mu, c0, T, lf))
    co, ro = mo(M, c0, T, mu, 10.0 ** lf)
    cn, rn = mn(M, c0, T, mu, 10.0 ** lf)
    cs = R.crit(a)
    pc = R.piece_of(R.w_of_chi(c0, cs))
    reg = (a >= R.REGION_A_MIN) & (lf >= R.REGION_LF_MIN)
    row = dict(n=int(len(M)), sample="M 5-100 Msun (log), alpha 0.14-0.5, chi0 0-0.99, T 1e5-1.4e10 yr (log), log10 f 13-15.75, mu T <= 0.13")
    for nm, m in (("alpha_0p14_0p2", ~reg & (a < 0.2)), ("alpha_0p2_0p36_f_below_1e15", ~reg & (a >= 0.2) & (a < 0.36)), ("alpha_above_0p36_f_below_1e15", ~reg & (a >= 0.36)), ("in_region", reg)):
        both = m & np.isin(ro, (0, 1)) & np.isin(rn, (0, 1))
        d = np.abs(cn - co)
        row[nm] = dict(n=int(m.sum()), regime_share_old={str(k): round(float(np.mean(ro[m] == k)), 4) for k in (0, 1, 3, 5)},
                       regime_share_new={str(k): round(float(np.mean(rn[m] == k)), 4) for k in (0, 1, 3, 5)}, both_01=int(both.sum()),
                       dchi_above_0p01=int((d[both] > 0.01).sum()), dchi_above_0p03=int((d[both] > TOL).sum()), dchi_above_0p1=int((d[both] > 0.1).sum()),
                       dchi_max=float(d[both].max()) if both.any() else None,
                       above_0p03_by_piece={str(p): int((both & (d > TOL) & (pc == p)).sum()) for p in R.PIECES if (both & (d > TOL) & (pc == p)).any()})
    out["band"] = row
    save_part("lookup", out)
    print(json.dumps(out, indent=1))


def part_check():
    """新しい表(候補)に、export_chisr8.py の確かめを回す。基準の曲線(E25 の refs8、E27 の直接の解)は前の運動論(8・10 準位)の解
    なので、値が変わる範囲(alpha >= 0.2、f >= 1e15 GeV)では合わなくて当然。範囲の内と外に分けて数える。"""
    import export_chisr8 as X
    import chisr8
    import sr
    mo, mn, path = _models()
    X.TAB, X.PATH = NEW, path
    with np.load(path) as z:
        tab = chisr8.unpack(z)
    out = dict(table_file_MB=round(os.path.getsize(path) / 1e6, 2))
    out["equal"] = X.check_equal(mn, tab)
    print("equal:", json.dumps(out["equal"]), flush=True)
    out["packing"] = X.check_packing(mn)
    print("packing:", json.dumps(out["packing"]), flush=True)
    out["edges"] = X.check_edges(mn, tab)
    print("edges:", json.dumps(out["edges"]), flush=True)
    for nm, model in (("new", mn), ("old", mo)):
        d = X.check_direct(model, check=False)
        rows = []
        for r in d.pop("rows"):
            r["alpha"] = float(sr.alpha_of(r["M"], r["mu"]))
            r["in_region"] = bool(r["alpha"] >= R.REGION_A_MIN and r["lf"] >= R.REGION_LF_MIN)
            rows.append(r)
        d["points_in_region"] = int(sum(r["in_region"] for r in rows))
        d["points_above_0p03"] = [r for r in rows if r["max_diff_01"] is not None and r["max_diff_01"] > TOL]
        out["direct_" + nm] = d
        print("direct", nm, json.dumps({k: v for k, v in d.items()}), flush=True)
    zr = np.load(os.path.join(OUT, "work", "refs8_merged.npz"))
    reg = (zr["alpha"] >= R.REGION_A_MIN) & (zr["f"] >= 10.0 ** R.REGION_LF_MIN)
    for nm, model in (("new", mn), ("old", mo)):
        rep, worst = X.check_refs8(model, check=False)
        known = np.isin(zr["pid"], rep["known_wrong_references_not_replaced"])
        cmp_ = (worst >= 0) & ~known
        rep["by_region"] = {k: dict(points=int(m.sum()), points_compared=int((cmp_ & m).sum()), points_above_0p03=int((cmp_ & m & (worst > TOL)).sum()),
                                    points_above_0p1=int((cmp_ & m & (worst > 0.1)).sum()), max_err=float(worst[cmp_ & m].max()) if (cmp_ & m).any() else None,
                                    by_piece={str(int(p)): dict(points_compared=int((cmp_ & m & (zr["piece"] == p)).sum()), points_above_0p03=int((cmp_ & m & (zr["piece"] == p) & (worst > TOL)).sum()))
                                              for p in np.unique(zr["piece"][cmp_ & m])})
                            for k, m in (("in_region", reg), ("outside_region", ~reg))}
        bad = np.flatnonzero(cmp_ & ~reg & (worst > TOL))
        rep["outside_region_above_0p03"] = [dict(pid=int(zr["pid"][i]), piece=int(zr["piece"][i]), alpha=float(zr["alpha"][i]), log10_f=float(np.log10(zr["f"][i])), M=float(zr["M"][i]),
                                                 chi0=float(zr["chi0"][i]), max_err=float(worst[i])) for i in bad[np.argsort(-worst[bad])][:40]]
        rep["points_above_tol"] = rep["points_above_tol"][:40]
        out["refs8_" + nm] = rep
        np.save(os.path.join(CAND, f"refs8_worst_{nm}.npy"), worst)
        print("refs8", nm, json.dumps({k: v for k, v in rep.items() if k not in ("points_above_tol", "outside_region_above_0p03")}), flush=True)
    save_part("check", out)


# ---------- 新しい運動論(印 108・110)で照合の点を直接解いて、新しい表と比べる ----------
REFS_CAP = 1000000                       # 直接の解の上限(本番の節と同じ)


def _refs_levels(alpha, piece):
    """照合の点を解く運動論の印(表の節と同じ分け方: 区分 1・0 の alpha 0.119--0.203 は 110、ほかは 108)。"""
    return 110 if (piece in (1, 0) and 0.119 <= alpha <= 0.203) else 108


def _refs_new_point(args):
    import warnings
    import time
    warnings.simplefilter("ignore")
    import kinn
    import e25_refs8 as E25
    import e32_trunc
    pid, M, c0, mu, f, lev = args
    t0 = time.time()
    out = dict(pid=int(pid), levels=int(lev), chi=np.full(E25.NG, np.nan, np.float32), n_valid=0, status=2, reason="", secs=0.0)
    try:
        b = e32_trunc.evolve_radau_checked(R._system(lev), M, c0, mu, f, E25.TG[-1], E25.TG, max_nfev=REFS_CAP)
        chi = np.asarray(kinn.chi_of(b), float)[:E25.NG]
        out["chi"][:len(chi)] = chi
        out.update(n_valid=int(b.n_valid), status=int(b.status), reason=str(b.reason))
    except Exception as e:                       # noqa: BLE001
        out["reason"] = ("error: " + repr(e))[:200]
    out["secs"] = time.time() - t0
    return out


def refs_new_sample(seed=36, full=False):
    """直接解く点: (a) 新しい表が前の運動論の基準と 0.03 より大きくちがう点すべて、(b) 範囲の内の残りから 120、(c) 範囲のすぐ下
    (alpha >= 0.2、1e13 <= f < 1e15 GeV)の残りから 120、(d) ほかの範囲の外から 60。区分 0・-1・-2 の点(基準の曲線は 211 から育つ BH を持たない)。
    full = True: 区分 0・-1・-2 の点すべて(前の基準と比べられなかった点も。組の分け方は同じ)。"""
    zr = np.load(os.path.join(OUT, "work", "refs8_merged.npz"))
    worst = np.load(os.path.join(CAND, "refs8_worst_new.npy"))
    a, lf, pc = zr["alpha"], np.log10(zr["f"]), zr["piece"]
    reg = (a >= R.REGION_A_MIN) & (lf >= R.REGION_LF_MIN)
    below = (a >= R.REGION_A_MIN) & (lf >= 13.0) & (lf < R.REGION_LF_MIN)
    ok = (worst >= 0) & np.isin(pc, (0, -1, -2))
    rng = np.random.default_rng(seed)
    groups = {}
    groups["differs"] = np.flatnonzero(ok & (worst > TOL))
    rest = ok & (worst <= TOL)
    if full:
        rest = np.isin(pc, (0, -1, -2)) & ~(ok & (worst > TOL))
    for nm, m, k in (("in_region", rest & reg, 120), ("below_region", rest & below, 120), ("elsewhere", rest & ~reg & ~below, 60)):
        idx = np.flatnonzero(m)
        groups[nm] = idx if full else np.sort(rng.choice(idx, min(k, len(idx)), replace=False))
    return zr, worst, groups


def part_refs_new(nproc=10, full=False):
    import multiprocessing as mp
    zr, worst, groups = refs_new_sample(full=full)
    path = os.path.join(OUT, "work", "e32_refs_new.npz")
    done = {}
    if os.path.exists(path):
        with np.load(path, allow_pickle=True) as z:
            done = {int(p): dict(pid=int(p), levels=int(l), chi=c, n_valid=int(n), status=int(s), reason=str(r), secs=float(t))
                    for p, l, c, n, s, r, t in zip(z["pid"], z["levels"], z["chi"], z["n_valid"], z["status"], z["reason"], z["secs"])}
    idx = np.unique(np.concatenate(list(groups.values())))
    todo = [(int(zr["pid"][i]), float(zr["M"][i]), float(zr["chi0"][i]), float(zr["mu"][i]), float(zr["f"][i]), _refs_levels(float(zr["alpha"][i]), int(zr["piece"][i])))
            for i in idx if int(zr["pid"][i]) not in done]
    print(f"{len(idx)} points, {len(todo)} to solve", {k: len(v) for k, v in groups.items()}, flush=True)

    def save():
        v = list(done.values())
        np.savez_compressed(path, pid=np.array([x["pid"] for x in v]), levels=np.array([x["levels"] for x in v]), chi=np.array([x["chi"] for x in v]),
                            n_valid=np.array([x["n_valid"] for x in v]), status=np.array([x["status"] for x in v]), reason=np.array([x["reason"] for x in v]),
                            secs=np.array([x["secs"] for x in v]))
    if todo:
        todo.sort(key=lambda x: -x[5])                                   # 印 110(遅い)を先に
        with mp.Pool(nproc) as pool:
            for k, r in enumerate(pool.imap_unordered(_refs_new_point, todo)):
                done[r["pid"]] = r
                if (k + 1) % 20 == 0 or k + 1 == len(todo):
                    save()
                    print(f"{k + 1}/{len(todo)} solved", flush=True)
    part_refs_new_eval(full)


def part_refs_new_eval(full=False):
    import kinn
    import e25_refs8 as E25
    import export_chisr8 as X
    zr, worst, groups = refs_new_sample(full=full)
    mo, mn, _ = _models()
    with np.load(os.path.join(OUT, "work", "e32_refs_new.npz"), allow_pickle=True) as z:
        sol = {int(p): (z["chi"][i].astype(float), int(z["n_valid"][i]), int(z["status"][i]), str(z["reason"][i]), float(z["secs"][i]), int(z["levels"][i])) for i, p in enumerate(z["pid"])}
    TG, NG = E25.TG, E25.NG
    inT = (TG >= E25.T_LO) & (TG <= E25.T_HI)
    lt = np.log(TG)
    zf = np.load(os.path.join(OUT, "work", "refs8_fixed_points.npz"))
    fixed = {int(p): (zf["chi"][i].astype(float), int(zf["n_valid"][i])) for i, p in enumerate(zf["pid"]) if int(zf["status"][i]) in (0, -1) and int(zf["n_valid"][i]) > 0}
    rows = []
    for nm, idx in groups.items():
        for i in idx:
            pid = int(zr["pid"][i])
            if pid not in sol:
                continue
            chi, nv, st, reason, secs, lev = sol[pid]
            a_, lf_ = float(zr["alpha"][i]), float(np.log10(zr["f"][i]))
            row = dict(group=nm, pid=pid, piece=int(zr["piece"][i]), alpha=a_, log10_f=lf_, M=float(zr["M"][i]), chi0=float(zr["chi0"][i]), levels=lev,
                       in_region=bool(a_ >= R.REGION_A_MIN and lf_ >= R.REGION_LF_MIN), status=st, n_valid=nv, reason=reason, secs=secs,
                       table_vs_old_reference=float(worst[i]))
            if nv >= 2:
                args = (np.full(NG, zr["M"][i]), np.full(NG, zr["chi0"][i]), TG, np.full(NG, zr["mu"][i]), np.full(NG, zr["f"][i]))
                okref = np.zeros(NG, bool)
                okref[:nv] = True
                okref &= lt <= lt[nv - 1] - np.log1p(X.DELTA)
                base = okref[:nv] & inT[:nv]
                for tnm, model in (("new_table", mn), ("old_table", mo)):
                    c, r = model(*args)
                    d = kinn._tol_dist(TG[:nv], c[:nv], chi[:nv], X.DELTA)
                    m = base & np.isin(r[:nv], (0, 1))
                    row[tnm] = dict(ages_01=int(m.sum()), max_err_01=float(d[m].max()) if m.any() else None, ages_above_tol=int((d[m] > TOL).sum()),
                                    ages_5=int((base & (r[:nv] == 5)).sum()), max_err_5=float(d[base & (r[:nv] == 5)].max()) if (base & (r[:nv] == 5)).any() else None,
                                    ages_3=int((base & (r[:nv] == 3)).sum()))
                ref, nvr = (zr["chi"][i].astype(float), int(zr["n_valid"][i])) if pid not in fixed else fixed[pid]
                n2 = min(nv, nvr)
                if n2 >= 2:
                    d = kinn._tol_dist(TG[:n2], chi[:n2], ref[:n2], X.DELTA)
                    m = inT[:n2] & (lt[:n2] <= lt[n2 - 1] - np.log1p(X.DELTA))
                    row["new_kinetics_vs_old_reference"] = float(d[m].max()) if m.any() else None
            rows.append(row)

    def summ(rs, tnm):
        x = np.array([r[tnm]["max_err_01"] for r in rs if tnm in r and r[tnm]["max_err_01"] is not None])
        return dict(points=len(rs), compared=int(len(x)), ages_01=int(sum(r[tnm]["ages_01"] for r in rs if tnm in r)), above_0p03=int((x > TOL).sum()),
                    ages_above_tol=int(sum(r[tnm]["ages_above_tol"] for r in rs if tnm in r)), max=float(x.max()) if len(x) else None,
                    q95=float(np.quantile(x, 0.95)) if len(x) else None)
    out = dict(cap=REFS_CAP, points=len(rows), full=int(sum(r["status"] == 0 for r in rows)), not_full=[dict(pid=r["pid"], reason=r["reason"], n_valid=r["n_valid"], alpha=r["alpha"], log10_f=r["log10_f"], levels=r["levels"]) for r in rows if r["status"] != 0],
               core_hours=float(sum(r["secs"] for r in rows) / 3600), levels={str(l): int(sum(r["levels"] == l for r in rows)) for l in (108, 110)})
    out["by_group"] = {g: dict(new_table=summ([r for r in rows if r["group"] == g], "new_table"), old_table=summ([r for r in rows if r["group"] == g], "old_table"),
                               kinetics_changed_above_0p03=int(sum((r.get("new_kinetics_vs_old_reference") or 0) > TOL for r in rows if r["group"] == g)))
                       for g in groups}
    out["by_region"] = {k: dict(new_table=summ([r for r in rows if r["in_region"] == v], "new_table"), old_table=summ([r for r in rows if r["in_region"] == v], "old_table"))
                        for k, v in (("in_region", True), ("outside_region", False))}
    out["all"] = dict(new_table=summ(rows, "new_table"), old_table=summ(rows, "old_table"))
    out["new_table_above_0p03"] = sorted([dict(group=r["group"], pid=r["pid"], piece=r["piece"], alpha=round(r["alpha"], 4), log10_f=round(r["log10_f"], 3), M=round(r["M"], 2),
                                               chi0=round(r["chi0"], 4), max_err_01=r["new_table"]["max_err_01"], ages_above_tol=r["new_table"]["ages_above_tol"], ages_01=r["new_table"]["ages_01"],
                                               table_vs_old_reference=r["table_vs_old_reference"], new_kinetics_vs_old_reference=r.get("new_kinetics_vs_old_reference"))
                                          for r in rows if "new_table" in r and (r["new_table"]["max_err_01"] or 0) > TOL], key=lambda r: -r["max_err_01"])
    out["by_piece"] = {str(p): dict(new_table=summ([r for r in rows if r["piece"] == p], "new_table"), old_table=summ([r for r in rows if r["piece"] == p], "old_table")) for p in (0, -1, -2)}
    out["secs_median"], out["secs_max"] = float(np.median([r["secs"] for r in rows])), float(max(r["secs"] for r in rows))
    out["ages_by_regime_new_table"] = {k: int(sum(r["new_table"][k] for r in rows if "new_table" in r)) for k in ("ages_01", "ages_3", "ages_5")}
    out["ages_by_regime_old_table"] = {k: int(sum(r["old_table"][k] for r in rows if "old_table" in r)) for k in ("ages_01", "ages_3", "ages_5")}
    x5 = np.array([r["new_table"]["max_err_5"] for r in rows if "new_table" in r and r["new_table"]["max_err_5"] is not None])
    out["flag5_new_table"] = dict(points=int(len(x5)), above_0p03=int((x5 > TOL).sum()), max=float(x5.max()) if len(x5) else None)
    if not full:
        out["rows"] = rows
    else:
        np.savez_compressed(os.path.join(OUT, "work", "e32_refs_new_rows.npz"), rows=json.dumps(rows))
    save_part("refs_new_all" if full else "refs_new", out)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


# ---------- 211 から育つ BH(区分 1)の見本: 基準の曲線がないので、E19 の照合の点から選んで新しい運動論で直接解く ----------
def refs_p1_sample(seed=37):
    """E19 の照合の点(out/e19_validate_<種>.npz)のうち区分 1 の点から: 範囲の内(alpha > 0.2035、f >= 1e15 GeV)100、範囲のすぐ下
    (alpha > 0.2035、1e13 <= f < 1e15 GeV)50、alpha < 0.119 から 30。10 準位の帯(alpha 0.119--0.2035。印 110 で、上限に達する節が多い)は
    入れない。pid は 種 x 10000 + 番号。"""
    import e25_refs8 as E25
    cols = {k: [] for k in ("pid", "M", "chi0", "mu", "f", "alpha")}
    for sd in E25.SEEDS:
        z = np.load(os.path.join(OUT, f"e19_validate_{sd}.npz"))
        a, p, inr = E25.classify(z["M"], z["chi0"], z["mu"], z["f"])
        sel = np.flatnonzero(inr & (p == 1) & (z["chi0"] <= R.CHI_TOP))
        for k, v in (("pid", sd * 10000 + sel), ("M", z["M"][sel]), ("chi0", z["chi0"][sel]), ("mu", z["mu"][sel]), ("f", z["f"][sel]), ("alpha", a[sel])):
            cols[k].append(v)
    c = {k: np.concatenate(v) for k, v in cols.items()}
    lf = np.log10(c["f"])
    hi = c["alpha"] > float(R.A_NODES[R.A_NODES >= R.REGION_A_MIN][0])
    rng = np.random.default_rng(seed)
    groups = {}
    for nm, m, k in (("in_region", hi & (lf >= R.REGION_LF_MIN), 100), ("below_region", hi & (lf >= 13.0) & (lf < R.REGION_LF_MIN), 50), ("alpha_below_0p119", c["alpha"] < 0.119, 30)):
        idx = np.flatnonzero(m)
        groups[nm] = np.sort(rng.choice(idx, min(k, len(idx)), replace=False))
    return c, groups, {nm: int(m.sum()) for nm, m in (("in_region", hi & (lf >= R.REGION_LF_MIN)), ("below_region", hi & (lf >= 13.0) & (lf < R.REGION_LF_MIN)), ("alpha_below_0p119", c["alpha"] < 0.119))}


def part_refs_p1(nproc=3):
    import multiprocessing as mp
    import kinn
    import e25_refs8 as E25
    import export_chisr8 as X
    c, groups, avail = refs_p1_sample()
    path = os.path.join(OUT, "work", "e32_refs_p1.npz")
    done = {}
    if os.path.exists(path):
        with np.load(path) as z:
            done = {int(p): dict(pid=int(p), levels=int(l), chi=ch, n_valid=int(n), status=int(s), reason=str(r), secs=float(t))
                    for p, l, ch, n, s, r, t in zip(z["pid"], z["levels"], z["chi"], z["n_valid"], z["status"], z["reason"], z["secs"])}
    idx = np.unique(np.concatenate(list(groups.values())))
    todo = [(int(c["pid"][i]), float(c["M"][i]), float(c["chi0"][i]), float(c["mu"][i]), float(c["f"][i]), 108) for i in idx if int(c["pid"][i]) not in done]
    print(f"{len(idx)} points, {len(todo)} to solve", {k: len(v) for k, v in groups.items()}, "available", avail, flush=True)

    def save():
        v = list(done.values())
        np.savez_compressed(path, pid=np.array([x["pid"] for x in v]), levels=np.array([x["levels"] for x in v]), chi=np.array([x["chi"] for x in v]),
                            n_valid=np.array([x["n_valid"] for x in v]), status=np.array([x["status"] for x in v]), reason=np.array([x["reason"] for x in v]),
                            secs=np.array([x["secs"] for x in v]))
    if todo:
        with mp.Pool(nproc) as pool:
            for k, r in enumerate(pool.imap_unordered(_refs_new_point, todo)):
                done[r["pid"]] = r
                if (k + 1) % 10 == 0 or k + 1 == len(todo):
                    save()
                    print(f"{k + 1}/{len(todo)} solved", flush=True)
    mo, mn, _ = _models()
    TG, NG = E25.TG, E25.NG
    inT = (TG >= E25.T_LO) & (TG <= E25.T_HI)
    lt = np.log(TG)
    rows = []
    for nm, ix in groups.items():
        for i in ix:
            r = done[int(c["pid"][i])]
            nv = r["n_valid"]
            row = dict(group=nm, pid=r["pid"], alpha=float(c["alpha"][i]), log10_f=float(np.log10(c["f"][i])), M=float(c["M"][i]), chi0=float(c["chi0"][i]), status=r["status"],
                       n_valid=nv, reason=r["reason"], secs=r["secs"], t_valid_yr=float(TG[nv - 1]) if nv else 0.0)
            if nv >= 2:
                chi = r["chi"].astype(float)
                args = (np.full(NG, c["M"][i]), np.full(NG, c["chi0"][i]), TG, np.full(NG, c["mu"][i]), np.full(NG, c["f"][i]))
                base = inT[:nv] & (lt[:nv] <= lt[nv - 1] - np.log1p(X.DELTA))
                for tnm, model in (("new_table", mn), ("old_table", mo)):
                    cc, rg = model(*args)
                    d = kinn._tol_dist(TG[:nv], cc[:nv], chi[:nv], X.DELTA)
                    m = base & np.isin(rg[:nv], (0, 1))
                    m5 = base & (rg[:nv] == 5)
                    row[tnm] = dict(ages_01=int(m.sum()), max_err_01=float(d[m].max()) if m.any() else None, ages_above_tol=int((d[m] > TOL).sum()), ages_5=int(m5.sum()),
                                    max_err_5=float(d[m5].max()) if m5.any() else None, ages_3=int((base & (rg[:nv] == 3)).sum()))
            rows.append(row)

    def summ(rs, tnm):
        x = np.array([r[tnm]["max_err_01"] for r in rs if tnm in r and r[tnm]["max_err_01"] is not None])
        x5 = np.array([r[tnm]["max_err_5"] for r in rs if tnm in r and r[tnm]["max_err_5"] is not None])
        return dict(points=len(rs), compared=int(len(x)), ages_01=int(sum(r[tnm]["ages_01"] for r in rs if tnm in r)), above_0p03=int((x > TOL).sum()),
                    ages_above_tol=int(sum(r[tnm]["ages_above_tol"] for r in rs if tnm in r)), max=float(x.max()) if len(x) else None, q95=float(np.quantile(x, 0.95)) if len(x) else None,
                    ages_5=int(sum(r[tnm]["ages_5"] for r in rs if tnm in r)), ages_3=int(sum(r[tnm]["ages_3"] for r in rs if tnm in r)),
                    flag5_points=int(len(x5)), flag5_above_0p03=int((x5 > TOL).sum()), flag5_max=float(x5.max()) if len(x5) else None)
    out = dict(cap=REFS_CAP, points=len(rows), available=avail, full=int(sum(r["status"] == 0 for r in rows)),
               not_full=[dict(group=r["group"], pid=r["pid"], reason=r["reason"], t_valid_yr=r["t_valid_yr"], alpha=r["alpha"], log10_f=r["log10_f"]) for r in rows if r["status"] != 0],
               core_hours=float(sum(r["secs"] for r in rows) / 3600), secs_median=float(np.median([r["secs"] for r in rows])), secs_max=float(max(r["secs"] for r in rows)),
               by_group={g: dict(new_table=summ([r for r in rows if r["group"] == g], "new_table"), old_table=summ([r for r in rows if r["group"] == g], "old_table")) for g in groups},
               new_table_above_0p03=sorted([dict(group=r["group"], pid=r["pid"], alpha=round(r["alpha"], 4), log10_f=round(r["log10_f"], 3), M=round(r["M"], 2), chi0=round(r["chi0"], 4),
                                                 max_err_01=r["new_table"]["max_err_01"], ages_above_tol=r["new_table"]["ages_above_tol"], ages_01=r["new_table"]["ages_01"])
                                            for r in rows if "new_table" in r and (r["new_table"]["max_err_01"] or 0) > TOL], key=lambda r: -r["max_err_01"]),
               rows=rows)
    save_part("refs_p1", out)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


# ---------- 範囲のすぐ下で、作り直さなかった節(前の系の解のまま)が、新しい系の解と合うか ----------
def _curve_rows(LT, RZ, key, tau):
    """節の結果の準位 LT (n, 501)・戻り RZ (n, 325) から曲線 chi(tau) を戻す(_node_chi と同じ戻し方)。"""
    n, nt = len(key), len(tau)
    L5 = np.repeat(np.asarray(LT, np.float32)[:, None, None, None, :], 2, axis=3)
    Z5 = np.repeat(np.asarray(RZ, np.float32)[:, None, None, None, :], 2, axis=3)
    out = np.empty((n, nt))
    lq1 = np.log10(tau)
    zi = np.zeros(nt, int)
    for i, k in enumerate(key):
        p = int(k[0])
        cs = tuple(np.full(nt, float(c)) for c in R.crit(float(R.A_NODES[k[1]])))
        b, _ = R._corner_b(L5, Z5, np.full(nt, i), zi, zi, zi, np.zeros(nt), lq1)
        out[i] = np.asarray(R.chi_of_w(R.w_of_b(b, p, np.full(nt, float(R.S_NODES[p][k[2]]))), cs), float)
    return out


def band_sample(seed=38, per_piece=(60, 40, 40, 20)):
    """範囲のすぐ下(alpha >= 0.2226、1e13 <= f < 1e15 GeV)で、作り直さなかった全年齢の節のうち、作り直した節と隣り合う節
    (alpha・初期スピンの位置・f のどれかで一つ隣)から、区分ごとに無作為に選ぶ。"""
    zn = np.load(NEW)
    rng = np.random.default_rng(seed)
    out = []
    ia0 = int(np.flatnonzero(R.A_NODES >= 0.22)[0])
    for p, m in zip(R.PIECES, per_piece):
        tg = R.PIECE_TAG[p]
        lv, st = zn[f"levels_{tg}"], zn[f"status_{tg}"]
        new = lv >= 100
        nb = np.zeros_like(new)
        for ax in (0, 1, 2):
            for sh in (1, -1):
                r = np.roll(new, sh, axis=ax)
                sl = [slice(None)] * 4
                sl[ax] = 0 if sh == 1 else -1
                r[tuple(sl)] = False
                nb |= r
        lfm = (R.LF_NODES >= 13.0) & (R.LF_NODES < R.REGION_LF_MIN)
        cand = (st == 0) & ~new & nb & (np.arange(len(R.A_NODES)) >= ia0)[:, None, None, None] & lfm[None, None, :, None]
        idx = np.argwhere(cand)
        for i in sorted(rng.choice(len(idx), min(m, len(idx)), replace=False)):
            out.append((int(p),) + tuple(int(x) for x in idx[i]))
    return out


def _band_run(keys, path, nproc):
    """節の一覧 keys を新しい系(印 108)で解き(解いた節は path に残して使い回す)、新しい表の節の曲線と比べた行を返す。"""
    import multiprocessing as mp
    import kinn
    done = {}
    if os.path.exists(path):
        with np.load(path) as z:
            done = {tuple(int(x) for x in k): (z["LT"][i], z["RZ"][i], int(z["status"][i]), float(z["tau_valid"][i]), float(z["secs"][i]), str(z["reason"][i])) for i, k in enumerate(z["key"])}
    todo = sorted([k + (REFS_CAP, 108) for k in keys if k not in done], key=lambda k: -k[3])       # f の大きい(速い)節から
    print(f"{len(keys)} nodes, {len(todo)} to solve", flush=True)
    if todo:
        with mp.Pool(nproc) as pool:
            for j, r in enumerate(pool.imap_unordered(R.solve_node_safe, todo)):
                done[tuple(int(x) for x in r["key"])] = (r["LT"], r["RZ"], int(r["status"]), float(r["tau_valid"]), float(r["secs"]), str(r["reason"]))
                if (j + 1) % 20 == 0 or j + 1 == len(todo):
                    ks = list(done)
                    np.savez_compressed(path, key=np.array(ks), LT=np.array([done[k][0] for k in ks]), RZ=np.array([done[k][1] for k in ks]), status=np.array([done[k][2] for k in ks]),
                                        tau_valid=np.array([done[k][3] for k in ks]), secs=np.array([done[k][4] for k in ks]), reason=np.array([done[k][5] for k in ks]))
                    print(f"{j + 1}/{len(todo)} solved", flush=True)
    import sr
    zn = np.load(NEW)
    key = np.array(keys)
    tau = R.TAU_GRID[::2]
    tau = tau[(tau >= 1e-14) & (tau <= TAU_USE)]
    c_tab = _node_chi(zn, key, tau)
    c_new = _curve_rows(np.array([done[k][0] for k in keys]), np.array([done[k][1] for k in keys]), key, tau)
    rows = []
    for i, k in enumerate(keys):
        st, tv = done[k][2], done[k][3]
        m = tau <= (tv if st else np.inf)
        row = dict(key=list(k), piece=k[0], alpha=float(R.A_NODES[k[1]]), log10_f=float(R.LF_NODES[k[3]]), M=float(R.M_NODES[k[4]]), status_new=st, tau_valid_new=tv, reason=done[k][5],
                   secs=done[k][4], d=float("nan"), d_use=float("nan"), tau_at_max=None)
        if m.sum() >= 2:
            d = kinn._tol_dist(tau[m], c_tab[i, m], c_new[i, m], DT_REL)
            mu = row["alpha"] / sr.alpha_of(row["M"], 1.0)
            u = (tau[m] >= mu * T_USE[0]) & (tau[m] <= mu * T_USE[1])
            row.update(d=float(d.max()), tau_at_max=float(tau[m][int(np.argmax(d))]), d_use=float(d[u].max()) if u.any() else float("nan"))
        rows.append(row)
    return rows


def part_band(nproc=10):
    rows = _band_run(band_sample(), os.path.join(OUT, "work", "e32_band_nodes.npz"), nproc)
    x = np.array([r["d"] for r in rows])
    out = dict(nodes=len(rows), cap=REFS_CAP, full=int(sum(r["status_new"] == 0 for r in rows)), all=_dist_summary(x),
               use_range_of_ages=_dist_summary(np.array([r["d_use"] for r in rows])),
               by_piece={str(p): _dist_summary(np.array([r["d"] for r in rows if r["piece"] == p])) for p in R.PIECES},
               above_0p03=sorted([r for r in rows if r["d"] > TOL], key=lambda r: -r["d"]), core_hours=float(sum(r["secs"] for r in rows) / 3600), rows=rows)
    save_part("band", out)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


BANDMAP_LF = (13.0, 14.75)               # 範囲の下で、どこまで新しい系で解が変わるかを見る f の行(log10 f)。1e12 GeV の行は 1 節 1--7 分かかるので入れていない


def bandmap_sample(seed=39, per_cell=(20, 20, 6, 6)):
    """alpha >= 0.2 で、f の行ごと(log10 f = 13--14.75)・区分ごとに、作り直さなかった全年齢の節から無作為に選ぶ(隣り合うかは問わない)。"""
    zn = np.load(NEW)
    rng = np.random.default_rng(seed)
    out = []
    am = R.A_NODES >= R.REGION_A_MIN
    for p, m in zip(R.PIECES, per_cell):
        tg = R.PIECE_TAG[p]
        lv, st = zn[f"levels_{tg}"], zn[f"status_{tg}"]
        for kf in np.flatnonzero((R.LF_NODES >= BANDMAP_LF[0]) & (R.LF_NODES <= BANDMAP_LF[1])):
            idx = np.argwhere((st[:, :, kf, :] == 0) & (lv[:, :, kf, :] < 100) & am[:, None, None])
            for i in sorted(rng.choice(len(idx), min(m, len(idx)), replace=False)):
                out.append((int(p), int(idx[i][0]), int(idx[i][1]), int(kf), int(idx[i][2])))
    return out


def part_bandmap(nproc=10):
    rows = _band_run(bandmap_sample(), os.path.join(OUT, "work", "e32_bandmap_nodes.npz"), nproc)
    lfs = sorted({r["log10_f"] for r in rows})

    def cell(rs):
        x = np.array([r["d"] for r in rs])
        u = np.array([r["d_use"] for r in rs])
        return dict(n=len(rs), above_0p03=int((x > TOL).sum()), above_0p1=int((x > 0.1).sum()), max=float(np.nanmax(x)) if len(x) else None,
                    use_above_0p03=int((u > TOL).sum()), use_max=float(np.nanmax(u)) if np.isfinite(u).any() else None)
    out = dict(nodes=len(rows), cap=REFS_CAP, full=int(sum(r["status_new"] == 0 for r in rows)), core_hours=float(sum(r["secs"] for r in rows) / 3600),
               not_full=[dict(key=r["key"], reason=r["reason"], tau_valid_new=r["tau_valid_new"]) for r in rows if r["status_new"] != 0],
               by_log10_f={f"{lf:.2f}": dict(all=cell([r for r in rows if r["log10_f"] == lf]), **{str(p): cell([r for r in rows if r["log10_f"] == lf and r["piece"] == p]) for p in R.PIECES})
                           for lf in lfs},
               by_piece={str(p): cell([r for r in rows if r["piece"] == p]) for p in R.PIECES},
               by_alpha={f"{a:.4f}": cell([r for r in rows if r["alpha"] == a]) for a in sorted({r["alpha"] for r in rows})},
               above_0p03=sorted([r for r in rows if r["d"] > TOL], key=lambda r: -r["d"]), rows=rows)
    save_part("bandmap", out)
    print(json.dumps({k: v for k, v in out.items() if k not in ("rows", "above_0p03")}, indent=1))


# ---------- 本番の節を、公開コードの解(E33 の見本 48 節で解いてあるもの)と比べる ----------
def part_wm():
    """E33 の見本の 48 節で、(a) 束ね直した表の節の曲線(本番の解。作り直さなかった節は前の解)が、E33 が公開コードと比べた手元の解 ours と
    同じか、(b) 表の節の曲線と公開コードの解(N_max = 8・7、節の印と同じ準位に絞った解 Kown)の差、を測る。前の表の節も同じに測る。
    公開コードの実行は E33 のもの(Refs/code/wm_runs_nodes*。新しい実行はしない)。物差しは E33 と同じ(mu T <= 0.13、時刻のずれ 2%)。"""
    import kinn
    import e33_nmax8 as E33
    zo, zn = np.load(OLD), np.load(NEW)
    ours = E33._ours()
    tau = R.TAU_GRID[(R.TAU_GRID >= 1e-12) & (R.TAU_GRID <= TAU_USE)]
    dirs = {"N7": "wm_runs_nodes7", "N8": "wm_runs_nodes8", "K12": E33.KSETS["K12"][2], "K10": E33.KSETS["K10"][2]}
    rows = []
    for g, key, lev in E33.node_items():
        tag = "p%d_a%d_s%d_f%d_m%d" % key
        nd = json.load(open(os.path.join(E33.CODE, "wm_runs_nodes7", tag, "node.json")))
        mu = nd["mu"]
        k1 = np.array([key])
        tg = R.PIECE_TAG[key[0]]
        row = dict(group=g, key=list(key), levels_sample=lev, alpha=nd["alpha"], log10_f=float(np.log10(nd["f"])), M=nd["M"],
                   in_region=bool(nd["alpha"] >= R.REGION_A_MIN - 1e-9 and np.log10(nd["f"]) >= R.REGION_LF_MIN - 1e-9))
        sol, end = {}, {}
        for nm, z in (("new", zn), ("old", zo)):
            st, tv, lv = int(z[f"status_{tg}"][key[1:]]), float(z[f"tau_valid_{tg}"][key[1:]]), int(z[f"levels_{tg}"][key[1:]])
            row[f"levels_{nm}"], row[f"status_{nm}"], row[f"tau_valid_{nm}"] = lv, st, tv
            sol[nm], end[nm] = _node_chi(z, k1, tau)[0], (tv if st else np.inf)
        o = ours.get(key)
        if o is not None and o["n_valid"] > 1:
            to, co = R.TAU_GRID[:o["n_valid"]], np.array(o["chi"])
            ok = to > 0
            sol["ours"], end["ours"] = np.interp(np.log(tau), np.log(to[ok]), co[ok], left=co[ok][0]), float(o["tau_valid"])
        for nm, sub in dirs.items():
            w = E33.read_wm(os.path.join(E33.CODE, sub, tag))
            if w is not None:
                sol[nm], end[nm] = E33.at(w, tau / mu), float(w["t"][-1] * mu)
        if ("K10" if lev == 108 else "K12") in sol:
            kk = "K10" if lev == 108 else "K12"
            sol["Kown"], end["Kown"] = sol[kk], end[kk]
        for a in ("new", "old"):
            for b in ("ours", "N8", "N7", "Kown"):
                if b in sol:
                    m = tau <= min(end[a], end[b]) * 1.0000001
                    if m.sum() >= 2:
                        d = kinn._tol_dist(tau[m], sol[a][m], sol[b][m], DT_REL)
                        su = m & (tau / mu >= T_USE[0]) & (tau / mu <= T_USE[1])
                        row[f"{a}_vs_{b}"] = dict(max_tol=float(d.max()), common_tau_end=float(tau[m][-1]), full=bool(tau[m][-1] >= tau[-1] * 0.999999),
                                                  max_tol_use=float(kinn._tol_dist(tau[su], sol[a][su], sol[b][su], DT_REL).max()) if su.sum() >= 2 else None)
        rows.append(row)
        f = lambda k: "-" if k not in row else "%.3f%s" % (row[k]["max_tol"], "" if row[k]["full"] else " (to %.1g)" % row[k]["common_tau_end"])   # noqa: E731
        print("%-7s %-20s lev %3d/%3d a %.3f lf %5.2f M %3.0f | new-ours %s | new-N8 %s | new-Kown %s | new-N7 %s | old-N8 %s | old-Kown %s" % (
            g, key, row["levels_old"], row["levels_new"], row["alpha"], row["log10_f"], row["M"], f("new_vs_ours"), f("new_vs_N8"), f("new_vs_Kown"), f("new_vs_N7"), f("old_vs_N8"), f("old_vs_Kown")), flush=True)

    def summ(k, sel=lambda r: True, need_full=True):
        v = [r for r in rows if sel(r) and k in r and (not need_full or r[k]["full"])]
        y = np.array([r[k]["max_tol"] for r in v])
        return dict(n=len(v), within_0p01=int((y <= 0.01).sum()), within_0p03=int((y <= TOL).sum()), above_0p03=int((y > TOL).sum()), max=float(y.max()) if len(y) else None,
                    above=[dict(key=r["key"], alpha=r["alpha"], log10_f=r["log10_f"], M=r["M"], d=r[k]["max_tol"], d_use=r[k]["max_tol_use"], levels_new=r["levels_new"]) for r in v if r[k]["max_tol"] > TOL])
    keys = [f"{a}_vs_{b}" for a in ("new", "old") for b in ("ours", "N8", "N7", "Kown")]
    out = dict(n_nodes=len(rows), nodes_replaced_in_new_table=int(sum(r["levels_new"] >= 100 for r in rows)), in_region=int(sum(r["in_region"] for r in rows)),
               new_vs_ours_any_range=summ("new_vs_ours", need_full=False),
               to_0p13={k: summ(k) for k in keys},
               in_region_to_0p13={k: summ(k, sel=lambda r: r["in_region"]) for k in keys},
               outside_region_to_0p13={k: summ(k, sel=lambda r: not r["in_region"]) for k in keys}, rows=rows)
    save_part("wm", out)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    part = sys.argv[1]
    if part == "h2test":
        part_h2test()
    elif part == "count":
        part_count()
    elif part == "change":
        part_change()
    elif part == "change_summary":
        part_change_summary()
    elif part == "lookup":
        part_lookup()
    elif part == "check":
        part_check()
    elif part in ("refs_new", "refs_new_all"):
        part_refs_new(int(sys.argv[2]) if len(sys.argv) > 2 else 10, full=part.endswith("all"))
    elif part == "wm":
        part_wm()
    elif part == "band":
        part_band(int(sys.argv[2]) if len(sys.argv) > 2 else 10)
    elif part == "bandmap":
        part_bandmap(int(sys.argv[2]) if len(sys.argv) > 2 else 10)
    elif part == "refs_p1":
        part_refs_p1(int(sys.argv[2]) if len(sys.argv) > 2 else 3)
    elif part in ("refs_new_eval", "refs_new_all_eval"):
        part_refs_new_eval(full="all" in part)
    else:
        raise SystemExit(__doc__)
