"""E110: 枝の行き来の範囲に印 5 を足した単体版の候補を out/work/e110_cand/ に作り、確かめる(2026-12-28)。share/chi_sr8 は書き換えない。

  ~/miniforge3/bin/python3 e110_flag5_alt.py build    候補を作る(e85_export・e85_selftest と同じ確かめを通す)→ out/e110_export.json、out/e110_cand_readme.json
  ~/miniforge3/bin/python3 e110_flag5_alt.py check    いまの単体版(share/chi_sr8)と比べる → out/e110_flag5_alt.json、out/e110_impact.json

足す印の規則(表だけから決める。解き直しはしない):
  表の f の軸で、となりあう 2 つの節の「準位を初めて下回る時刻」が、傾向(前後 2 つずつの組の傾きの中央値)を引いて 0.3 dex を越えて違う準位が
  501 のうち 30 以上あり(E97 と同じ)、その差の中央値が 1 dex 以上で、下側の節が log10 f = 11.25〜16.75 にある組を「大きな跳び」とする。
  区分と alpha の節ごとに、どれかの生まれたスピンの節・質量の節で大きな跳びのある f の節の範囲(いちばん下の組の下側の節から、いちばん上の組の上側の節まで)を取り、
  その範囲の節を、生まれたスピンと質量の節の全部について「未確定」にする。未確定の節に重みがかかる点は、いまの単体版の規則で印 5 になる(E85)。
  群 A: alpha の節 0.142〜0.223(E100〜E109 で行き来を確かめた範囲)。群 B: alpha の節 0.267 以上(最後まで解けず、行き来は確かめていない。E108)。
単体版のプログラム chi_sr8.py は変えない(表の中の未確定の印だけが増える)。
"""
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TAB = os.path.join(HERE, "out", "work", "reftab8_wm_20261218.npz")
CAND = "out/work/e110_cand"
SHARE = os.path.join(HERE, "..", "..", "share", "chi_sr8")
TAGS = ("p1", "p0", "m1", "m2")
LF_LO, LF_HI = 11.25, 16.75
N_LEV, DEX, MED = 30, 0.3, 1.0
A_SPLIT = 0.25                                             # 群 A と群 B の境


def masks():
    """区分の札 -> 束ねた表の節の形 [alpha, 生まれたスピン, f, 質量] の bool 配列。数え上げも返す。"""
    z = np.load(TAB)
    A, LF = z["A_NODES"], z["LF_NODES"]
    kf = np.flatnonzero(LF >= LF_LO)
    lf = LF[kf]
    n = len(lf)
    out, census = {}, []
    for tg in TAGS:
        LT = z["LT_" + tg][:, :, kf].astype(float)
        LT = np.where(np.isfinite(LT), LT, np.nan)
        slope = (LT[:, :, 1:] - LT[:, :, :-1]) / np.diff(lf)[None, None, :, None, None]
        hit = np.zeros(LT.shape[:2] + (n - 1, LT.shape[3]), bool)
        with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("ignore")
            for i in range(n - 1):
                nb = [k for k in (i - 2, i - 1, i + 1, i + 2) if 0 <= k < n - 1]
                J = (slope[:, :, i] - np.nanmedian(np.stack([slope[:, :, k] for k in nb]), axis=0)) * (lf[i + 1] - lf[i])
                big = np.abs(np.nan_to_num(J, nan=0.0)) > DEX
                med = np.nanmedian(np.where(big, J, np.nan), axis=-1)
                hit[:, :, i] = (big.sum(-1) >= N_LEV) & (np.abs(med) >= MED) & (lf[i] <= LF_HI)
        mk = np.zeros(z["status_" + tg].shape, bool)
        for ia in np.flatnonzero(hit.any(axis=(1, 2, 3))):
            ks = np.flatnonzero(hit[ia].any(axis=(0, 2)))
            k0, k1 = int(kf[ks[0]]), int(kf[ks[-1]]) + 1
            mk[ia, :, k0:k1 + 1, :] = True
            census.append(dict(piece=tg, alpha=float(A[ia]), group="A" if A[ia] < A_SPLIT else "B", log10f=[float(LF[k0]), float(LF[k1])],
                               cells_with_jump=[[float(lf[k]), int(hit[ia, :, k].sum())] for k in ks], nodes=int(mk[ia].sum())))
        mk &= z["status_" + tg] >= 0
        out[tg] = mk
    return out, census


def build():
    import e85_export as X85
    import e85_selftest as S85
    os.makedirs(CAND, exist_ok=True)
    shutil.copyfile(os.path.join(SHARE, "chi_sr8.py"), os.path.join(CAND, "chi_sr8.py"))
    mk, census = masks()
    for c in census:
        print(c["piece"], "%.4f" % c["alpha"], c["group"], c["log10f"], c["cells_with_jump"])
    json.dump(dict(rule=dict(levels=N_LEV, dex=DEX, median_dex=MED, log10f=[LF_LO, LF_HI]), census=census, new_nodes={tg: int(m.sum()) for tg, m in mk.items()}),
              open("out/e110_mask.json", "w"), indent=1)
    X85.main(cand=CAND, report="out/e110_export.json", extra_und=mk)
    S85.main(cand=CAND, report="out/e110_cand_readme.json")


def check():
    sys.path.insert(0, SHARE)
    import importlib.util
    import export_chisr8 as X
    import e109_impact as I
    from chi_sr8 import ChiSR8
    old = ChiSR8(os.path.join(SHARE, "chi_sr8_tables.npz"))
    spec = importlib.util.spec_from_file_location("chi_sr8_cand", os.path.join(CAND, "chi_sr8.py")); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    new = mod.ChiSR8(os.path.join(CAND, "chi_sr8_tables.npz"))
    assert open(os.path.join(CAND, "chi_sr8.py")).read() == open(os.path.join(SHARE, "chi_sr8.py")).read()
    with np.load(os.path.join(SHARE, "chi_sr8_tables.npz")) as zo, np.load(os.path.join(CAND, "chi_sr8_tables.npz")) as zn:
        assert set(zo.files) == set(zn.files)
        diff = [k for k in zo.files if not np.array_equal(zo[k], zn[k], equal_nan=zo[k].dtype.kind == "f")]
        assert all(k.startswith("und_") for k in diff), diff                           # 表の違いは未確定の印だけ
        und = {k: [int(zo[k].sum()), int(zn[k].sum()), int((zo[k] & ~zn[k]).sum())] for k in sorted(zn.files) if k.startswith("und_")}
        assert all(v[2] == 0 for v in und.values())
    rep = dict(tables_differ_only_in=diff, und_nodes_old_new_removed=und, samples={})

    def cmp(name, M, c0, T, mu, f):
        co, ro = old(M, c0, T, mu, f); lo_o, hi_o, _ = old.bounds(M, c0, T, mu, f)
        cn, rn = new(M, c0, T, mu, f); lo_n, hi_n, _ = new.bounds(M, c0, T, mu, f)
        ch = ro != rn
        assert np.array_equal(co, cn)                                                  # 値は変わらない
        assert np.all((ro[ch] == 1) & (rn[ch] == 5))                                   # 印の変わり方は 1 -> 5 だけ
        assert np.array_equal(lo_o[~ch], lo_n[~ch]) and np.array_equal(hi_o[~ch], hi_n[~ch])
        assert np.all((lo_n <= cn) & (cn <= hi_n))
        a = old.alpha(M, mu)
        inA = (a >= 0.142) & (a <= 0.2226) & (np.log10(f) >= 14.0) & (np.log10(f) <= 15.75)
        d = dict(n=int(len(M)), old=X.shares(ro), new=X.shares(rn), changed=float(ch.mean()), changed_in_box_A=float(ch[inA].mean()) if inA.any() else None,
                 share_in_box_A=float(inA.mean()), new_flag5_width_median=float(np.median((hi_n - lo_n)[ch])) if ch.any() else None)
        rep["samples"][name] = d
        print(name, d, flush=True)

    for name, fn, seed in (("broad", X.sample_broad, 111), ("population", X.sample_pop, 112)):
        cmp(name, *fn(np.random.default_rng(seed), 400000))
    rng = np.random.default_rng(113); n = 400000
    for nm, mu12 in (("mu0.71_M20-45_age1e7-1e10", 0.71), ("mu1.0_M20-45_age1e7-1e10", 1.0)):
        for sp in ("1g", "fast"):
            cc = np.minimum(rng.beta(0.69, 2.28, n), 0.99) if sp == "1g" else rng.uniform(0.6, 0.9, n)
            cmp(nm + "_" + sp, rng.uniform(20, 45, n), cc, 10 ** rng.uniform(7, 10, n), np.full(n, mu12 * 1e-12), 10 ** rng.uniform(11.25, 20.5, n))
    # alpha の帯ごとの割合(E92 と同じ面: mu 61 点、log10 f 75 点、年齢の分位点 16 個、z = 0.3。質量 5 通りをまとめる)
    sys.path.insert(0, os.path.join(HERE, "..", "..", "share", "ages"))
    from ages import AgeModel
    am = AgeModel()
    MU = np.geomspace(1e-13, 1e-11, 61); LFg = np.linspace(11.25, 20.5, 75)
    MUg, LG = np.meshgrid(MU, LFg, indexing="ij")
    bands = [(0.008, 0.05), (0.05, 0.10), (0.10, 0.15), (0.15, 0.21), (0.21, 0.30), (0.30, 0.40), (0.40, 0.50)]
    rep["by_alpha"] = {}
    for name, gen, chi0 in (("2G_chi0.69", 2, 0.69), ("1G_chi0.30", 1, 0.30), ("1G_chi0.90", 1, 0.90)):
        T = np.asarray(am.nodes(gen, np.array([0.3]), K=16))[0]
        acc = {b: [[], []] for b in bands}
        for M in (10.0, 20.0, 30.0, 40.0, 60.0):
            a = old.alpha(M, MU)
            so = np.zeros(MUg.shape); sn = np.zeros(MUg.shape)
            for Tk in T:
                so += np.isin(old(M, chi0, Tk, MUg, 10.0 ** LG)[1], (3, 5)) / 16
                sn += np.isin(new(M, chi0, Tk, MUg, 10.0 ** LG)[1], (3, 5)) / 16
            for lo, hi in bands:
                sel = (a >= lo) & (a < hi)
                if sel.any():
                    acc[(lo, hi)][0].append(so[sel]); acc[(lo, hi)][1].append(sn[sel])
        rep["by_alpha"][name] = {"%.3g-%.3g" % b: [float(np.concatenate(v[0]).mean()), float(np.concatenate(v[1]).mean())] for b, v in acc.items() if v[0]}
        print(name, {k: [round(x, 3) for x in v] for k, v in rep["by_alpha"][name].items()}, flush=True)
    # E109 の数え方を候補の表で: 差が 0.03 を越える年齢で値を返す所が残るか。印 5 の両端が 2 つの枝を挟むかも数える
    res = I.main(tables=os.path.join(CAND, "chi_sr8_tables.npz"), out=os.path.join(HERE, "out", "e110_impact.json"))
    left = {}
    for s in res["sets"]:
        if s["pairs"]:
            v = [x["affected_map_valid_share"] for x in s["by"].values() if x["affected_map_valid_share"] is not None]
            left["%s a=%.4f c0=%.2f" % (s["source"], s["alpha"], s["chi0"])] = [min(v), max(v)] if v else None
    rep["e109_affected_ages_with_value_minmax"] = left
    print(left)
    json.dump(rep, open(os.path.join(HERE, "out", "e110_flag5_alt.json"), "w"), indent=1)


if __name__ == "__main__":
    os.chdir(HERE)
    {"build": build, "check": check}[sys.argv[1]]()
