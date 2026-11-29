"""E27: 窓の走査。ボソンの質量 mu と 1 世代目の質量 M を振って、同じ f で「GW241011 の主星(2 世代目)が回転を保つ」と
「1 世代目が回転を失う」が両立する度合い W を出す(2026-11-28、ユーザー「Window scan」)。

E22 の窓(mu = 0.71e-12 eV、M = 10--25 Msun)を、mu = 0.1--4e-12 eV、M = 5--80 Msun に広げる。chi_SR は公開している単体版
(share/chi_sr、E21 の版)、年齢は E22 の模型(share/ages)。定義は E22 と同じ:
  P_keep(mu, f)   : GW241011 の主星(19.6 Msun、生まれたスピン 0.72 か 0.78)が、2 世代目の年齢の分布について、0.69 以上を保つ確率。
  P_drop(mu, M, f): 1 世代目(質量 M、生まれたスピン 0.7)が、1 世代目の年齢の分布について、目標のスピン以下になる確率。
  W(mu, M)        : max_f min(P_keep, P_drop)。年齢を固定すれば、窓があるとき 1、ないとき 0。
「回転を失う」の目標は三通り:
  crit : 211 の臨界スピン + delta(E22 と同じ。mu = 0.71e-12 eV で E22 の W を再現することを確かめる)。
         臨界スピンが高くて、0.7 から 0.1 も落ちずに目標に届く質量(c1 + delta > 0.6)は「試験にならない」として除く。
  ff   : 同じ mu・M・年齢の自由場の値(この版の log10 f = 20.5 の値)+ delta。自由場が集団に当てはまる(E26)ので、
         自己相互作用があっても自由場と同じ所まで落ちることを求める。重い BH(自由場で 322 の臨界まで落ちる)にも使える。
         自由場でも 0.1 より落ちない質量(中央の年齢で)は「試験にならない」として除く。
  obs2 : obs と同じ曲線の両側 delta 以内(|chi - 曲線| <= delta)。obs は片側(曲線 + delta 以下)なので、曲線よりずっと下まで
         落ちる模型も通る。積み上がりの位置を再現するかを見るには両側が要る(査読で加えた)。
  obs  : 集団の当てはめが好む質量 mu_obs = 0.75e-12 eV の自由場の値(同じ M・年齢)+ delta。観測された積み上がりの曲線を、
         模型の mu によらず固定した目標。322 の臨界スピンの曲線は、質量が半分のボソンの 211 の臨界スピンの曲線と同じ
         (chi_c は alpha / m だけの関数)なので、mu が mu_obs と違う模型が同じ曲線を作れるかを見るために要る。
印: 印 3(模型の外。chi0 を返す)の点は、返した値のまま(失う側には悲観的、保つ側には楽観的)と、322 の臨界まで落ちるとした値
(README の両端)の両方で W を出す(W_pes、W_opt)。印 4・5(約束の外)の割合は、W を与える f での値を記録する。
出力: out/e27.json(要約)、out/e27_maps.npz(地図の配列。図は e27_window_scan.py plot)
実行: cd research && ~/miniforge3/bin/python3 calc/e27_window_scan.py [scan|plot]
"""
import json
import os
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
SHARE = os.path.join(HERE, "..", "..", "share")
for d in ("ages", "chi_sr"):
    sys.path.insert(0, os.path.join(SHARE, d))
import ages  # noqa: E402
import chi_sr  # noqa: E402

# E22 と同じ定義
Z1, Z2 = 0.2, 0.05
KEEP, M2G, CHI1G = 0.69, 19.6, 0.7
ONE = {"field": dict(), "old": dict(kappa1=0.0)}
TWO = {"wide": dict(), "peak": dict(family2="lognormal", t2med=5e7, s2=0.7, t2lo=1e5), "slow": dict(t2lo=3e8), "agn": dict(t2lo=1e4, t2hi=1e7)}
C2G = (0.72, 0.78)
DELTAS = (0.05, 0.15)          # 0.05 は E22 と同じ。0.15 は集団解析の積み上がりの幅(E26 の sigma_SR ~ 0.15)
K_AGE = 200
LF = np.round(np.arange(9.0, 20.5 + 1e-9, 0.1), 1)
LF_FREE = 20.5
MUS = np.geomspace(0.1e-12, 4.0e-12, 49)
MS = np.unique(np.concatenate([np.geomspace(5.0, 80.0, 49), [10, 15, 20, 25, 30, 40, 50, 60, 70]]))
NEED = 0.1                     # 「試験になる」ために要る、0.7 からの落ち幅


MU_OBS = 0.75e-12             # 集団の当てはめが好む質量(E26 の 0.75、arXiv:2609.02678 の 0.71 +0.18 -0.11)。目標 obs の曲線を決める
TARGETS = ("crit", "ff", "obs", "obs2")
_G = {}


def _low(model, alpha):
    """値のない点(印 3)が落ちうる下の端。単体版は 322 の臨界(README の両端。これまでと同じ)。模型が low_end を持てば
    それを使う(新しい表は 544 の臨界、e27_newtable.py)。"""
    return model.low_end(alpha) if hasattr(model, "low_end") else model.chic(alpha, 2)


def _scan_mu(i):
    """一つの mu について、P_keep と P_drop を f の格子で出す(並列の一本)。"""
    model, f, T1, T2, obs = _G["model"], _G["f"], _G["T1"], _G["T2"], _G["obs"]
    mu = MUS[i]
    out = {"i": i, "keep": {}, "keep_flag": {}, "drop": {}, "drop_flag": {}, "testable": {}, "ffmed": {}}
    a2 = float(model.alpha(np.array([M2G]), np.array([mu]))[0])
    c22 = float(_low(model, np.array([min(a2, 0.5)]))[0]) if a2 <= 0.5 else 1.0
    for n2 in TWO:
        for c0 in C2G:
            c, r = model(M2G, c0, T2[n2][None, :], mu, f[:, None])                 # (F, K)
            out["keep"][(n2, c0, "opt")] = np.mean(c >= KEEP, axis=1)              # 印 3 は chi0 のまま(保つ側に楽観的)
            out["keep"][(n2, c0, "pes")] = np.mean(np.where(r == 3, np.minimum(c0, c22), c) >= KEEP, axis=1)
            out["keep_flag"][(n2, c0)] = np.stack([np.mean(r == 3, axis=1), np.mean((r == 4) | (r == 5), axis=1)], axis=1)
    a = model.alpha(MS, np.full(len(MS), mu))
    out["alpha"] = a
    ac = np.minimum(a, 0.5)
    c1 = np.where(a <= 0.5, model.chic(ac, 1), 1.0)
    c2 = np.where(a <= 0.5, _low(model, ac), 1.0)
    for n1 in ONE:
        T = T1[n1]
        c, r = model(MS[:, None, None], CHI1G, T[None, None, :], mu, f[None, :, None])      # (M, F, K)
        cf, rf = model(MS[:, None], CHI1G, T[None, :], mu, 10.0 ** LF_FREE)                 # (M, K)
        co = np.where(r == 3, np.minimum(CHI1G, c2[:, None, None]), c)                      # 印 3 を 322 の臨界まで落とす(楽観的)
        cfo = np.where(rf == 3, np.minimum(CHI1G, c2[:, None]), cf)
        ob_p, ob_o = obs[n1]                                                                # 観測の曲線(mu_obs の自由場)。(M, K)
        out["drop_flag"][n1] = np.stack([np.mean(r == 3, axis=2), np.mean((r == 4) | (r == 5), axis=2)], axis=2)
        out["ffmed"][n1] = np.median(cf, axis=1)
        for d in DELTAS:
            out["drop"][(n1, "crit", d, "pes")] = np.mean(c <= (c1 + d)[:, None, None], axis=2)
            out["drop"][(n1, "crit", d, "opt")] = np.mean(co <= (c1 + d)[:, None, None], axis=2)
            out["testable"][(n1, "crit", d)] = (c1 + d) <= CHI1G - NEED
            out["drop"][(n1, "ff", d, "pes")] = np.mean(c <= cf[:, None, :] + d, axis=2)
            out["drop"][(n1, "ff", d, "opt")] = np.mean(co <= cfo[:, None, :] + d, axis=2)
            out["testable"][(n1, "ff", d)] = np.median(cf, axis=1) + d <= CHI1G - NEED
            # obs: 失う側に悲観的 = 自分は返した値のまま・目標は低いほう。楽観的 = 自分は 322 の臨界まで・目標は高いほう
            out["drop"][(n1, "obs", d, "pes")] = np.mean(c <= ob_o[:, None, :] + d, axis=2)
            out["drop"][(n1, "obs", d, "opt")] = np.mean(co <= ob_p[:, None, :] + d, axis=2)
            out["testable"][(n1, "obs", d)] = np.median(ob_p, axis=1) + d <= CHI1G - NEED
            # obs2: 観測の曲線の両側 delta 以内(下に行きすぎても外れ)。査読(2026-11-28)で加えた
            out["drop"][(n1, "obs2", d, "pes")] = np.mean(np.abs(c - ob_o[:, None, :]) <= d, axis=2)
            if hasattr(model, "low_end"):          # 両端を返す模型: 幅 [co, c] が目標の幅と重なれば、楽観的には通る
                out["drop"][(n1, "obs2", d, "opt")] = np.mean((co <= ob_p[:, None, :] + d) & (c >= ob_p[:, None, :] - d), axis=2)
            else:
                out["drop"][(n1, "obs2", d, "opt")] = np.mean(np.abs(co - ob_p[:, None, :]) <= d, axis=2)
            out["testable"][(n1, "obs2", d)] = np.median(ob_p, axis=1) + d <= CHI1G - NEED
    return out


def run_scan(nproc=4):
    import multiprocessing as mp
    t0 = time.time()
    model = chi_sr.ChiSR(os.path.join(SHARE, "chi_sr", "chi_sr_tables.npz"))
    f = 10.0 ** LF
    T1 = {n: ages.AgeModel(**kw).nodes(1, Z1, K_AGE) for n, kw in ONE.items()}
    T2 = {n: ages.AgeModel(**kw).nodes(2, Z2, K_AGE) for n, kw in TWO.items()}
    aobs = model.alpha(MS, np.full(len(MS), MU_OBS))
    c2obs = np.where(aobs <= 0.5, _low(model, np.minimum(aobs, 0.5)), 1.0)
    obs = {}
    for n1 in ONE:                                                        # 観測の曲線: mu_obs の自由場の値(年齢の節ごと)
        cf, rf = model(MS[:, None], CHI1G, T1[n1][None, :], MU_OBS, 10.0 ** LF_FREE)
        obs[n1] = (cf, np.where(rf == 3, np.minimum(CHI1G, c2obs[:, None]), cf))            # 返した値のまま、印 3 を 322 の臨界へ
    _G.update(model=model, f=f, T1=T1, T2=T2, obs=obs)
    nmu, nM, nF = len(MUS), len(MS), len(LF)
    keep = {(n2, c0, b): np.zeros((nmu, nF)) for n2 in TWO for c0 in C2G for b in ("pes", "opt")}
    keep_flag = {(n2, c0): np.zeros((nmu, nF, 2)) for n2 in TWO for c0 in C2G}      # 印 3、印 4・5 の割合
    drop = {(n1, tg, d, b): np.zeros((nmu, nM, nF)) for n1 in ONE for tg in TARGETS for d in DELTAS for b in ("pes", "opt")}
    drop_flag = {n1: np.zeros((nmu, nM, nF, 2)) for n1 in ONE}
    testable = {(n1, tg, d): np.zeros((nmu, nM), bool) for n1 in ONE for tg in TARGETS for d in DELTAS}
    ff_med = {n1: np.zeros((nmu, nM)) for n1 in ONE}
    alpha = np.zeros((nmu, nM))
    with mp.get_context("fork").Pool(nproc) as pool:                      # macOS の既定(spawn)ではなく fork。表は親と共有
        for k, o in enumerate(pool.imap_unordered(_scan_mu, range(nmu), chunksize=1)):
            i = o["i"]
            alpha[i] = o["alpha"]
            for key, v in o["keep"].items():
                keep[key][i] = v
            for key, v in o["keep_flag"].items():
                keep_flag[key][i] = v
            for key, v in o["drop"].items():
                drop[key][i] = v
            for key, v in o["drop_flag"].items():
                drop_flag[key][i] = v
            for key, v in o["testable"].items():
                testable[key][i] = v
            for key, v in o["ffmed"].items():
                ff_med[key][i] = v
            if k % 8 == 0:
                print(f"  mu {k + 1}/{nmu} done, {time.time() - t0:.0f} s", flush=True)
    # W = max_f min(P_keep, P_drop)
    maps = {"MUS": MUS, "MS": MS, "LF": LF, "alpha": alpha}
    for n1 in ONE:
        maps[f"ffmed_{n1}"] = ff_med[n1]
        for n2 in TWO:
            for c0 in C2G:
                for tg in TARGETS:
                    for d in DELTAS:
                        key = f"{n2}_{c0}|{n1}|{tg}|{d}"
                        for b in ("pes", "opt"):
                            m = np.minimum(keep[(n2, c0, b)][:, None, :], drop[(n1, tg, d, b)])      # (mu, M, F)
                            j = np.argmax(m, axis=2)
                            W = np.take_along_axis(m, j[:, :, None], axis=2)[:, :, 0]
                            maps[f"W_{b}|{key}"] = W
                            if b == "pes":
                                maps[f"lf|{key}"] = LF[j]
                                fl = np.take_along_axis(drop_flag[n1], j[:, :, None, None], axis=2)[:, :, 0, :]
                                maps[f"flag3_1G|{key}"] = fl[:, :, 0]
                                maps[f"flag45_1G|{key}"] = fl[:, :, 1]
                                kf = keep_flag[(n2, c0)]                                            # (mu, F, 2)
                                idx = np.arange(nmu)[:, None]
                                maps[f"flag45_2G|{key}"] = kf[idx, j, 1]
                        maps[f"testable|{key}"] = testable[(n1, tg, d)]
    for (n2, c0, b), v in keep.items():
        maps[f"keep_{b}|{n2}_{c0}"] = v
    maps["obs_median_old"] = np.median(obs["old"][0], axis=1)
    maps["obs_median_field"] = np.median(obs["field"][0], axis=1)
    np.savez_compressed(os.path.join(OUT, "e27_maps.npz"), **maps)
    print(f"scan done in {time.time() - t0:.0f} s", flush=True)
    return maps


def summarize(maps):
    """要約: E22 の再現、mu = 0.75e-12 eV の質量ごとの W、各質量で W が最大になる mu。"""
    MUSg, MSg = maps["MUS"], maps["MS"]
    res = {"grid": {"mu_eV": [float(MUSg[0]), float(MUSg[-1]), len(MUSg)], "M_Msun": [float(MSg[0]), float(MSg[-1]), len(MSg)],
                    "log10_f": [float(LF[0]), float(LF[-1]), len(LF)], "K_ages": K_AGE},
           "definitions": {"keep": KEEP, "M2G": M2G, "chi0_1G": CHI1G, "deltas": list(DELTAS), "need_drop": NEED, "z_1G": Z1, "z_2G": Z2}}
    # 1. E22 の再現(mu = 0.71e-12 eV、目標 crit、delta = 0.05): 格子にない mu なので、その mu だけ計算し直す
    model = chi_sr.ChiSR(os.path.join(SHARE, "chi_sr", "chi_sr_tables.npz"))
    e22 = json.load(open(os.path.join(OUT, "e22.json")))["window"]["W"]
    chk = {}
    for name, lfg in (("e22_grid", np.linspace(10.5, 14.0, 141)), ("scan_grid", LF)):      # E22 と同じ f の格子と、走査の格子(0.1 桁)
        f = 10.0 ** lfg
        chk[name] = _e22_check(model, f, e22)
    res["e22_check"] = chk["e22_grid"]
    res["e22_check_max_abs_diff"] = max(abs(v["diff"]) for v in chk["e22_grid"].values())
    res["e22_check_scan_grid_max_abs_diff"] = max(abs(v["diff"]) for v in chk["scan_grid"].values())
    res["e22_check_scan_grid_all_below"] = bool(all(v["diff"] <= 1e-9 for v in chk["scan_grid"].values()))
    _rest_of_summary(maps, res)
    return res


def _e22_check(model, f, e22):
    chk = {}
    for n2 in ("wide", "peak", "slow", "agn"):
        Ta = ages.AgeModel(**TWO[n2]).nodes(2, Z2, 400)
        pk = np.mean(model(M2G, 0.78, Ta[None, :], 0.71e-12, f[:, None])[0] >= KEEP, axis=1)
        for n1 in ONE:
            Tb = ages.AgeModel(**ONE[n1]).nodes(1, Z1, 400)
            for M in (10.0, 15.0, 20.0, 25.0):
                c1 = float(model.chic(model.alpha(np.array([M]), np.array([0.71e-12])), 1)[0])
                pd = np.mean(model(M, CHI1G, Tb[None, :], 0.71e-12, f[:, None])[0] <= c1 + 0.05, axis=1)
                w = float(np.max(np.minimum(pk, pd)))
                ref = e22[f"{n2}_0.78|{n1}_{M:g}"]["W"]
                chk[f"{n2}_0.78|{n1}_{M:g}"] = {"W": round(w, 3), "W_e22": round(ref, 3), "diff": round(w - ref, 3)}
    return chk


def _rest_of_summary(maps, res):
    MUSg, MSg = maps["MUS"], maps["MS"]
    # 2. mu = 0.75e-12 eV と 0.40e-12 eV にいちばん近い格子点での、質量ごとの W
    for name, muv in (("0.75e-12", 0.75e-12), ("0.40e-12", 0.40e-12)):
        im = int(np.argmin(np.abs(np.log(MUSg / muv))))
        rows = {}
        for M in (10, 12, 15, 17, 20, 25, 30, 40, 50, 60, 70):
            jm = int(np.argmin(np.abs(MSg - M)))
            row = {"alpha": round(float(maps["alpha"][im, jm]), 3)}
            for key in ("peak_0.78|old", "peak_0.72|field", "wide_0.72|field", "agn_0.78|old"):
                for tg in TARGETS:
                    for d in DELTAS:
                        k = f"{key}|{tg}|{d}"
                        row[k] = {"W_pes": round(float(maps[f"W_pes|{k}"][im, jm]), 3), "W_opt": round(float(maps[f"W_opt|{k}"][im, jm]), 3),
                                  "log10_f": float(maps[f"lf|{k}"][im, jm]), "testable": bool(maps[f"testable|{k}"][im, jm]),
                                  "flag3_1G": round(float(maps[f"flag3_1G|{k}"][im, jm]), 3),
                                  "flag45_1G": round(float(maps[f"flag45_1G|{k}"][im, jm]), 3),
                                  "flag45_2G": round(float(maps[f"flag45_2G|{k}"][im, jm]), 3)}
            row["ff_median_spin_field"] = round(float(maps["ffmed_field"][im, jm]), 3)
            row["observed_median_spin_old"] = round(float(maps["obs_median_old"][jm]), 3)
            rows[str(M)] = row
        res[f"mu_grid_nearest_{name}"] = float(MUSg[im])
        res[f"at_mu_{name}"] = rows

    # 3. 各 mu で、試験になる質量の全部にわたる W の最小(「集団の全部が失い、GW241011 が保つ」ための度合い)と、その質量
    worst = {}
    for key in ("peak_0.78|old", "peak_0.72|field", "wide_0.72|field", "agn_0.78|old", "agn_0.72|old", "wide_0.78|old"):
        for tg in TARGETS:
            for d in DELTAS:
                k = f"{key}|{tg}|{d}"
                W, ok = maps[f"W_pes|{k}"], maps[f"testable|{k}"]
                Wo = maps[f"W_opt|{k}"]
                sel = (MSg >= 10) & (MSg <= 70)
                out = []
                for i in range(len(MUSg)):
                    m = ok[i] & sel
                    if not m.any():
                        out.append(None)
                        continue
                    jj = np.flatnonzero(m)
                    j = jj[np.argmin(W[i, jj])]
                    out.append({"mu": float(MUSg[i]), "W_min_pes": round(float(W[i, j]), 3), "M_at_min": round(float(MSg[j]), 1),
                                "W_min_opt": round(float(np.min(Wo[i, jj])), 3), "n_testable": int(m.sum()),
                                "M_testable": [round(float(MSg[jj[0]]), 1), round(float(MSg[jj[-1]]), 1)]})
                worst[k] = out
    res["worst_mass_per_mu"] = worst
    # 4. 年齢の組の全部(2 世代目 4 × 生まれたスピン 2 × 1 世代目 2 = 16 組)での確かめ(査読で加えた)
    combos = [f"{n2}_{c0}|{n1}" for n2 in TWO for c0 in C2G for n1 in ONE]
    i75, i40 = (int(np.argmin(np.abs(np.log(MUSg / v)))) for v in (0.75e-12, 0.40e-12))
    allsets = {}
    for tg in ("obs|0.15", "obs|0.05"):
        blk = {}
        for lab, lo, hi in (("17", 16.9, 17.1), ("20", 19.9, 20.1), ("25_43", 25.0, 43.0)):
            vals = {}
            for c in combos:
                sel = maps[f"testable|{c}|{tg}"][i75] & (MSg >= lo) & (MSg <= hi)
                if sel.any():
                    vals[c] = float(maps[f"W_pes|{c}|{tg}"][i75][sel].max())
            if vals:
                blk[lab] = {"max": round(max(vals.values()), 3), "set_of_max": max(vals, key=vals.get), "min": round(min(vals.values()), 3)}
        allsets[tg] = blk
    allsets["slow_at_mu0.40_obs0.15"] = {c: {str(M): round(float(maps[f"W_pes|{c}|obs|0.15"][i40, int(np.argmin(np.abs(MSg - M)))]), 3)
                                              for M in (10, 15, 20, 30, 40)} for c in combos if c.startswith("slow")}
    res["all_16_age_sets_at_mu0.75"] = allsets
    with open(os.path.join(OUT, "e27.json"), "w") as fo:
        json.dump(res, fo, indent=1)


# ---------- 曲線: 窓の f での 1 世代目のスピンと質量(目標を置かない見方) ----------
MU_CS = (0.75e-12, 0.40e-12)   # 集団の当てはめが好む質量と、その約半分(目標 obs の走査で窓が開いた質量)
LF_C = (12.0, 12.5, 13.0)
T_C = (1.5e9, 6e9)


def run_curves():
    """窓の f(GW241011 の主星が保ちうる f)での 1 世代目(chi0 = 0.7)のスピンを質量の関数で出し、観測された積み上がりの曲線
    (mu_obs = 0.75e-12 eV の自由場の値)と並べる。同じ f で GW241011 の主星が保つ確率も出す。"""
    model = chi_sr.ChiSR(os.path.join(SHARE, "chi_sr", "chi_sr_tables.npz"))
    M = np.geomspace(5.0, 80.0, 241)
    res = {"chi0": CHI1G, "M": [round(float(x), 3) for x in M], "mu_obs": MU_OBS, "observed": {}, "by_mu": {}}
    ag = np.linspace(0.02, 0.40, 381)                        # 臨界スピンは alpha / m の関数: chic(alpha, m = 2) = chic(alpha / 2, m = 1)
    res["crit_identity_max_abs_diff"] = float(np.max(np.abs(model.chic(ag, 2) - model.chic(ag / 2, 1))))
    for T in T_C:
        c, r = model(M, CHI1G, T, MU_OBS, 10.0 ** LF_FREE)
        res["observed"][f"T{T:.1e}"] = {"chi": [round(float(x), 4) for x in c], "flag": [int(x) for x in r]}
    for mu in MU_CS:
        a = model.alpha(M, np.full(len(M), mu))
        d = {"alpha": [round(float(x), 4) for x in a],
             "chic1": [round(float(x), 4) for x in np.where(a <= 0.5, model.chic(np.minimum(a, 0.5), 1), 1.0)],
             "chic2": [round(float(x), 4) for x in np.where(a <= 0.5, model.chic(np.minimum(a, 0.5), 2), 1.0)], "curves": {}, "keep": {}}
        for T in T_C:
            for lf in LF_C + (13.5, LF_FREE):
                c, r = model(M, CHI1G, T, mu, 10.0 ** lf)
                d["curves"][f"T{T:.1e}_lf{lf}"] = {"chi": [round(float(x), 4) for x in c], "flag": [int(x) for x in r]}
        for n2, kw in TWO.items():
            T2 = ages.AgeModel(**kw).nodes(2, Z2, 400)
            for c0 in C2G:
                d["keep"][f"{n2}_{c0}"] = {str(lf): round(float(np.mean(model(M2G, c0, T2, mu, 10.0 ** lf)[0] >= KEEP)), 3)
                                          for lf in LF_C + (13.5, 14.0, LF_FREE)}
        tab = {}                                             # 質量ごとの読み: 6 Gyr で、観測の曲線との差
        for Mv in (10, 12, 15, 17, 20, 25, 30, 40, 50, 60):
            j = int(np.argmin(np.abs(M - Mv)))
            tab[str(Mv)] = {"alpha": d["alpha"][j], "chic1": d["chic1"][j], "observed": res["observed"]["T6.0e+09"]["chi"][j],
                            **{f"lf{lf}": [d["curves"][f"T6.0e+09_lf{lf}"]["chi"][j], d["curves"][f"T6.0e+09_lf{lf}"]["flag"][j]]
                               for lf in LF_C + (13.5, LF_FREE)}}
        d["table_6Gyr"] = tab
        res["by_mu"][f"{mu:.2e}"] = d
    # mu_obs で、20 Msun の 1 世代目が 6 Gyr のうちに 211 の臨界スピンを離れる f と、その f で主星が 1e5 yr のあとに持つスピン
    lfs = (13.0, 14.0, 15.0, 16.0)
    c20 = model(20.0, CHI1G, 6e9, MU_OBS, 10.0 ** np.array(lfs))[0]
    c2g = model(M2G, 0.78, 1e5, MU_OBS, 10.0 ** np.array(lfs))[0]
    a1_07 = float(np.interp(0.7, model.chic(np.linspace(0.05, 0.6, 5501), 1), np.linspace(0.05, 0.6, 5501)))
    res["leave_211"] = {"log10_f": list(lfs), "chi_20Msun_6Gyr": [round(float(x), 3) for x in c20],
                        "chi_primary_1e5yr": [round(float(x), 3) for x in c2g],
                        "M_211_stops_chi0_0.7": {f"{mu:.2e}": round(a1_07 / float(model.alpha(np.array([1.0]), np.array([mu]))[0]), 1) for mu in MU_CS}}
    # 査読で加えた確かめ(どれも mu = 0.40e-12 eV の窓について)
    Mv = np.array([10.0, 15.0, 20.0, 30.0, 40.0])
    natal = {}
    for T in T_C:                                             # 生まれたスピンと年齢: 同じ生まれたスピンの観測の曲線と並べる
        for c0 in (0.3, 0.5, 0.7, 0.9):
            eo = model(Mv, c0, T, MU_OBS, 10.0 ** LF_FREE)[0]
            for lf in (12.5, 13.0):
                c = model(Mv, c0, T, 0.40e-12, 10.0 ** lf)[0]
                natal[f"T{T:.1e}_chi0{c0}_lf{lf}"] = {"M": Mv.tolist(), "chi": [round(float(x), 3) for x in c], "observed": [round(float(x), 3) for x in eo]}
    res["natal_spin_and_age"] = natal
    T2p = ages.AgeModel(**TWO["peak"]).nodes(2, Z2, 400)
    Mq = np.array([20.0, 30.0, 40.0])
    scal = {}
    for mo in (0.49e-12, 0.60e-12, 0.75e-12, 0.89e-12, 0.98e-12):   # 当てはめの質量の幅: mu = (0.40 / 0.75) mu_obs にとる
        mu = mo * 0.40 / 0.75
        eo = model(Mq, CHI1G, 6e9, mo, 10.0 ** LF_FREE)[0]
        for lf in (12.5, 13.0):
            c = model(Mq, CHI1G, 6e9, mu, 10.0 ** lf)[0]
            scal[f"mu_obs{mo:.2e}_lf{lf}"] = {"mu": mu, "max_abs_dev_20_30_40": round(float(np.max(np.abs(c - eo))), 3),
                                             "keep_peak_0.78": round(float(np.mean(model(M2G, 0.78, T2p, mu, 10.0 ** lf)[0] >= KEEP)), 3)}
    res["mu_obs_scaling"] = scal
    tt = np.geomspace(1e4, 1e10, 601)                         # ほかの高スピンの事象: 41 Msun、生まれたスピン 0.95 が 0.67 を下回る時刻
    fs = {}
    for lab, mu, lf in (("free_field_0.75e-12", 0.75e-12, LF_FREE), ("0.75e-12_lf12.5", 0.75e-12, 12.5), ("0.40e-12_lf12.5", 0.40e-12, 12.5),
                        ("0.40e-12_lf13.0", 0.40e-12, 13.0)):
        c, r = model(41.0, 0.95, tt, mu, 10.0 ** lf)
        k = np.flatnonzero(c < 0.67)
        fs[lab] = {"t_below_0.67_yr": float(tt[k[0]]) if len(k) else None, "chi_at_1e10yr": round(float(c[-1]), 3), "flags": sorted(set(int(x) for x in r))}
    fs["alpha_41Msun"] = {f"{mu:.2e}": round(float(model.alpha(np.array([41.0]), np.array([mu]))[0]), 3) for mu in MU_CS}
    res["fast_spinner_41Msun_chi0_0.95"] = fs
    with open(os.path.join(OUT, "e27_curves.json"), "w") as fo:
        json.dump(res, fo)
    return res


# ---------- 一つの f で、重い 1 世代目の全部が観測の曲線に乗るか(査読で加えた) ----------
def run_match():
    """W は質量ごとに f を選び、目標 obs は片側なので、「一つの f で、どの質量も観測の曲線の近くに来る」ことは言えない。
    ここでは年齢を固定し、mu ごとに、GW241011 の主星が 50% 以上保つ f のうち、質量の範囲の全部についての
    |chi_T - 観測の曲線| の最大(ずれ)がいちばん小さい f を探す。ずれが delta 以下になる mu の範囲を出す。"""
    model = chi_sr.ChiSR(os.path.join(SHARE, "chi_sr", "chi_sr_tables.npz"))
    mus = np.geomspace(0.1e-12, 1.0e-12, 41)
    lfs = np.round(np.arange(11.5, 14.0 + 1e-9, 0.05), 2)
    ranges = {"heavy_20_43": np.geomspace(20.0, 43.0, 24), "all_10_43": np.geomspace(10.0, 43.0, 40)}
    sets = {"peak_0.78": ("peak", 0.78), "peak_0.72": ("peak", 0.72), "wide_0.78": ("wide", 0.78), "wide_0.72": ("wide", 0.72),
            "agn_0.78": ("agn", 0.78), "slow_0.78": ("slow", 0.78)}
    keep = {}
    for nm, (n2, c0) in sets.items():
        T2 = ages.AgeModel(**TWO[n2]).nodes(2, Z2, K_AGE)
        keep[nm] = np.mean(model(M2G, c0, T2[None, None, :], mus[:, None, None], 10.0 ** lfs[None, :, None])[0] >= KEEP, axis=2)   # (mu, F)
    res = {"mu_eV": [float(x) for x in mus], "log10_f": [float(lfs[0]), float(lfs[-1]), len(lfs)], "keep_min": 0.5, "cases": {}}
    for T in (1.5e9, 6e9):
        for rn, Mh in ranges.items():
            E = model(Mh, CHI1G, T, MU_OBS, 10.0 ** LF_FREE)[0]
            c = model(Mh[None, None, :], CHI1G, T, mus[:, None, None], 10.0 ** lfs[None, :, None])[0]          # (mu, F, M)
            dev = np.abs(c - E[None, None, :]).max(axis=2)
            for nm, pk in keep.items():
                d = np.where(pk >= 0.5, dev, np.inf)
                j = np.argmin(d, axis=1)
                best = d[np.arange(len(mus)), j]
                k = int(np.argmin(best))
                out = {"dev": [round(float(x), 4) if np.isfinite(x) else None for x in best], "lf": [float(lfs[i]) for i in j],
                       "best": {"mu": float(mus[k]), "dev": round(float(best[k]), 3), "lf": float(lfs[j[k]]), "keep": round(float(pk[k, j[k]]), 3)},
                       "mu_range": {}}
                for thr in (0.05, 0.10, 0.15):
                    g = mus[best <= thr]
                    out["mu_range"][str(thr)] = [float(g.min()), float(g.max())] if len(g) else None
                res["cases"][f"T{T:.1e}|{rn}|{nm}"] = out
    with open(os.path.join(OUT, "e27_match.json"), "w") as fo:
        json.dump(res, fo)
    return res


# ---------- 図 ----------
# 色は一つの色相の濃淡(薄い = 0、濃い = 1)。色の見え方の型によらず、明るさの順で読める。印は斜線(色に頼らない)。
SEQ = ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
INK, INK2, MUTED, GRID, NOTEST = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#e9e8e3"
MU_FIT = (0.60, 0.71, 0.89)          # 集団の当てはめが好む mu [1e-12 eV](arXiv:2609.02678 の中央値と幅。CLAUDE.md)


def plot(panels, path, suptitle=None, bracket=0.15):
    """panels: [(地図の鍵, 図の題), ...]。色は W_pes。「試験にならない」所は灰色、W_opt - W_pes > bracket の所
    (表に値のない印 3 に答えが左右される所)は斜線。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Patch
    maps = np.load(os.path.join(OUT, "e27_maps.npz"))
    MUSg, MSg = maps["MUS"] / 1e-12, maps["MS"]
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ)
    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2, "xtick.color": MUTED,
                         "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "pdf.fonttype": 42})
    n = len(panels)
    fig, axs = plt.subplots(1, n, figsize=(3.55 * n + 0.9, 3.9), sharey=True, constrained_layout=True)
    axs = np.atleast_1d(axs)
    edge = lambda x: np.concatenate([[x[0] ** 1.5 / x[1] ** 0.5], np.sqrt(x[:-1] * x[1:]), [x[-1] ** 1.5 / x[-2] ** 0.5]])   # noqa: E731
    X, Y = edge(MSg), edge(MUSg)
    for ax, (key, title) in zip(axs, panels):
        W, Wo, ok = maps[f"W_pes|{key}"], maps[f"W_opt|{key}"], maps[f"testable|{key}"]
        ax.set_facecolor(NOTEST)
        pm = ax.pcolormesh(X, Y, np.ma.masked_where(~ok, W), cmap=cmap, vmin=0, vmax=1, shading="flat", rasterized=True)
        dep = (ok & (Wo - W > bracket)).astype(float)
        if dep.any():
            plt.rcParams["hatch.linewidth"] = 0.5
            cs = ax.contourf(MSg, MUSg, dep, levels=[0.5, 1.5], colors="none", hatches=["////"])
            cs.set_edgecolor(INK2)
            cs.set_linewidth(0.0)
        for v, ls in zip(MU_FIT, ((0, (4, 3)), "-", (0, (4, 3)))):
            ax.axhline(v, color=INK, lw=0.8 if ls == "-" else 0.6, ls=ls)
        ax.axvline(19.6, color=INK2, lw=0.6, ls=(0, (1, 2)))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([5, 10, 20, 30, 50, 80], ["5", "10", "20", "30", "50", "80"])
        ax.set_yticks([0.1, 0.2, 0.5, 1, 2, 4], ["0.1", "0.2", "0.5", "1", "2", "4"])
        ax.minorticks_off()
        ax.set_xlim(X[0], X[-1])
        ax.set_ylim(Y[0], Y[-1])
        ax.set_xlabel(r"first-generation BH mass [$M_\odot$]")
        ax.set_title(title, fontsize=8.5, color=INK, loc="left")
    axs[0].set_ylabel(r"boson mass $\mu$ [$10^{-12}$ eV]")
    axs[-1].text(X[-1] * 0.97, MU_FIT[1] * 1.04, "population fit", fontsize=7, color=INK, ha="right", va="bottom")
    axs[0].text(19.6 * 1.05, Y[0] * 1.08, "GW241011", fontsize=7, color=INK2, rotation=90, va="bottom")
    cb = fig.colorbar(pm, ax=axs, shrink=0.86, pad=0.02)
    cb.set_label("W = max over f of min(P keep, P lose)", color=INK2)
    cb.outline.set_edgecolor("#c3c2b7")
    hs = [Patch(facecolor=NOTEST, edgecolor="#c3c2b7", label="no test: free field does not spin these down either"),
          Patch(facecolor="white", edgecolor=INK2, hatch="////", label="answer depends on points the table has no value for (flag 3)")]
    fig.legend(handles=hs, loc="outside lower center", ncols=1, frameon=False, fontsize=7.5)
    if suptitle:
        fig.suptitle(suptitle, fontsize=10, color=INK, x=0.01, ha="left")
    fig.savefig(path)
    fig.savefig(os.path.splitext(path)[0] + ".png", dpi=170)
    return path


def plot_main(path, key="peak_0.78|old|obs|0.15", keep_key="peak_0.78", T=6e9, bracket=0.15):
    """まとめの図。(a)(b) 年齢 T の 1 世代目(0.7 で生まれた BH)のスピンと質量。窓の f の三つと、観測された積み上がりの曲線
    (0.75e-12 eV の自由場)。(a) は mu = 0.75e-12 eV、(b) は 0.40e-12 eV。丸は運動論(8・10 準位)で直接解いた値(e27_direct.py)。
    (c) W の地図(目標は観測の曲線 + 0.15)。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    cv = json.load(open(os.path.join(OUT, "e27_curves.json")))
    maps = np.load(os.path.join(OUT, "e27_maps.npz"))
    direct = {}
    for mu, fn in ((0.75e-12, "e27_direct.json"), (0.40e-12, "e27_direct_half.json")):
        dp = os.path.join(OUT, fn)
        direct[f"{mu:.2e}"] = json.load(open(dp))["points"] if os.path.exists(dp) else []
    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2, "xtick.color": MUTED,
                         "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "pdf.fonttype": 42,
                         "hatch.linewidth": 0.5})
    fig, axs = plt.subplots(1, 3, figsize=(13.2, 4.5), constrained_layout=True, gridspec_kw=dict(width_ratios=[1, 1, 1.02]))
    M = np.array(cv["M"])
    ramp = {12.0: "#86b6ef", 12.5: "#3987e5", 13.0: "#0d366b"}                     # 一つの色相の濃淡(f が大きいほど濃い)
    obs = cv["observed"][f"T{T:.1e}"]
    oko = np.array(obs["flag"]) != 3
    titles = {"7.50e-13": r"(a) boson mass $0.75\times10^{-12}$ eV", "4.00e-13": r"(b) boson mass $0.40\times10^{-12}$ eV (about half)"}
    for ax, (mk, d) in zip(axs[:2], cv["by_mu"].items()):
        ax.axhline(CHI1G, color=MUTED, lw=0.7, ls=(0, (1, 2)))
        ax.text(5.3, CHI1G + 0.012, "natal spin 0.7", fontsize=7.5, color=INK2)
        ax.plot(M[oko], np.array(obs["chi"])[oko], color=INK, lw=1.3, ls=(0, (5, 3)), zorder=3)
        hs = []
        nov = np.zeros(len(M), bool)
        for lf in LF_C:
            c = d["curves"][f"T{T:.1e}_lf{lf}"]
            chi, fl = np.array(c["chi"]), np.array(c["flag"])
            nov |= fl == 3
            ax.plot(M, np.where(fl != 3, chi, np.nan), color=ramp[lf], lw=2.0, zorder=4)
            e = int(np.floor(lf))
            lab = (r"$f=10^{%d}$ GeV" % e) if lf == e else (r"$f=10^{%.1f}$ GeV" % lf)
            hs.append(Line2D([], [], color=ramp[lf], lw=2.0, label="%s:  GW241011 keeps %.0f%%" % (lab, 100 * d["keep"][keep_key][str(lf)])))
            for q in direct[mk]:                                                   # 直接解いた値(有効な年齢が T に届く点だけ)
                if q["gen"] == "1G" and q["log10_f"] == lf and q["n_valid"] and q["valid_to_yr"] >= 0.999 * T:
                    k = int(np.argmin(np.abs(np.array(q["ages_yr"]) - T)))
                    ax.plot([q["M"]], [q["chi"][k]], marker="o", ms=6.0, mfc=ramp[lf], mec="#fcfcfb", mew=1.1, ls="none", zorder=6)
        if nov.any():
            ax.axvspan(M[nov].min(), 82, color=NOTEST, lw=0, zorder=0)
            ax.text(np.sqrt(M[nov].min() * 80), 0.03, "no table\nvalue at\nthese f", fontsize=7, color=INK2, ha="center")
        ax.set_xscale("log")
        ax.set_xticks([5, 10, 20, 30, 50, 80], ["5", "10", "20", "30", "50", "80"])
        ax.minorticks_off()
        ax.set_xlim(5, 80)
        ax.set_ylim(0, 0.82)
        ax.set_xlabel(r"first-generation BH mass [$M_\odot$]")
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=False, fontsize=7.5, handlelength=2.4, ncols=1)
        ax.set_title(titles[mk], fontsize=8.8, color=INK, loc="left")
    axs[0].set_ylabel("spin after %.0f Gyr (born at 0.7)" % (T / 1e9))
    axs[0].text(19, 0.15, "observed pile-up:\nfree field at\n$0.75\\times10^{-12}$ eV", fontsize=7.5, color=INK, va="top")
    axs[1].text(19, 0.15, "observed pile-up", fontsize=7.5, color=INK, va="top")
    if any(direct.values()):
        axs[1].plot([], [], marker="o", ms=6.0, mfc="#3987e5", mec="#fcfcfb", mew=1.1, ls="none")
        axs[1].text(5.3, 0.03, "dots: solved directly with the\n8- or 10-level kinetics", fontsize=7.5, color=INK2)
    # (c) 一つの f で、20--43 Msun の全部が観測の曲線にどこまで近づけるか(e27_match.json)
    bx = axs[2]
    mt = json.load(open(os.path.join(OUT, "e27_match.json")))
    mus = np.array(mt["mu_eV"]) / 1e-12
    bx.axhspan(0, 0.05, color="#dfe6ee", lw=0, zorder=0)
    bx.axhspan(0.05, 0.15, color="#eef2f6", lw=0, zorder=0)
    bx.text(0.103, 0.025, "within 0.05", fontsize=7.5, color=INK2, va="center")
    bx.text(0.103, 0.10, "within 0.15", fontsize=7.5, color=INK2, va="center")
    lines = [("T6.0e+09|heavy_20_43|peak_0.78", "#0d366b", "-", 2.0, "GW241011 about 50 Myr old, born at 0.78; BHs 6 Gyr old"),
             ("T1.5e+09|heavy_20_43|peak_0.72", "#3987e5", (0, (5, 2)), 2.0, "GW241011 about 50 Myr old, born at 0.72; BHs 1.5 Gyr old"),
             ("T6.0e+09|heavy_20_43|wide_0.72", "#86b6ef", (0, (1.2, 1.6)), 2.2, "GW241011 of any age (log-uniform), born at 0.72; BHs 6 Gyr old"),
             ("T6.0e+09|all_10_43|peak_0.78", INK2, (0, (6, 2, 1.2, 2)), 1.2, "first case, but counting BHs from 10 $M_\\odot$")]
    hc = []
    for key, col, ls, lw, lab in lines:
        y = np.array([np.nan if v is None else v for v in mt["cases"][key]["dev"]], float)
        bx.plot(mus, y, color=col, ls=ls, lw=lw, zorder=4)
        hc.append(Line2D([], [], color=col, ls=ls, lw=lw, label=lab))
    for v, lab in ((0.75, "(a)"), (0.40, "(b)")):
        bx.axvline(v, color=MUTED, lw=0.7, ls=(0, (1, 2)))
        bx.text(v * 1.03, 0.485, lab, fontsize=7.5, color=INK2, va="top")
    bx.set_xscale("log")
    bx.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0], ["0.1", "0.2", "0.3", "0.4", "0.5", "0.75", "1"])
    bx.minorticks_off()
    bx.set_xlim(0.1, 1.0)
    bx.set_ylim(0, 0.5)
    bx.set_xlabel(r"boson mass [$10^{-12}$ eV]")
    bx.set_ylabel("largest distance from the pile-up, 20-43 $M_\\odot$")
    bx.grid(axis="y", color=GRID, lw=0.5)
    bx.set_axisbelow(True)
    for sp in ("top", "right"):
        bx.spines[sp].set_visible(False)
    bx.set_title("(c) one f for all: best f that keeps GW241011 (50%)", fontsize=8.8, color=INK, loc="left")
    bx.legend(handles=hc, loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=False, fontsize=7.2, handlelength=3.2, ncols=1)
    fig.savefig(path)
    fig.savefig(os.path.splitext(path)[0] + ".png", dpi=170)
    return path


def _show(res):
    for name in ("0.75e-12", "0.40e-12"):
        rows = res[f"at_mu_{name}"]
        for combo in ("peak_0.78|old", "agn_0.78|old", "wide_0.72|field"):
            print("==", combo, " mu = %.3g eV  (W_pes/W_opt @ log10 f; nt = not a test)" % res[f"mu_grid_nearest_{name}"])
            for tg in ("crit|0.05", "ff|0.15", "obs|0.05", "obs|0.15"):
                print("  %-9s" % tg, "  ".join("%s:%.2f/%.2f@%.1f%s" % (M, v["W_pes"], v["W_opt"], v["log10_f"], "" if v["testable"] else "(nt)")
                                               for M, v in ((M, rows[M][f"{combo}|{tg}"]) for M in rows)))
    for k in ("peak_0.78|old|obs|0.15", "peak_0.78|old|obs|0.05", "agn_0.78|old|obs|0.15", "wide_0.72|field|obs|0.15", "peak_0.78|old|ff|0.15"):
        xs = [x for x in res["worst_mass_per_mu"][k] if x]
        best = max(xs, key=lambda x: x["W_min_pes"])
        print(k, "| best mu %.2e: W_min %.3f at M %.1f (opt %.3f)" % (best["mu"], best["W_min_pes"], best["M_at_min"], best["W_min_opt"]))
        print("    per mu [1e-12 eV]:", [(round(x["mu"] / 1e-12, 2), x["W_min_pes"], x["M_at_min"]) for x in xs[::3]])


def main():
    part = sys.argv[1] if len(sys.argv) > 1 else "scan"
    if part == "scan":
        maps = run_scan()
        res = summarize(maps)
        print("E22 check: max |W - W_e22| =", res["e22_check_max_abs_diff"])
        print("mu grid point nearest 0.75e-12:", res["mu_grid_nearest_0.75e-12"])
        _show(res)
    elif part == "summary":
        maps = dict(np.load(os.path.join(OUT, "e27_maps.npz")))
        res = summarize(maps)
        print("E22 check: max |W - W_e22| =", res["e22_check_max_abs_diff"], "(E22's f grid);", res["e22_check_scan_grid_max_abs_diff"],
              "(scan grid, all below:", res["e22_check_scan_grid_all_below"], ")")
        _show(res)
    elif part == "curves":
        res = run_curves()
        print("max |chic2(alpha) - chic1(alpha/2)| for alpha 0.02-0.40:", res["crit_identity_max_abs_diff"])
        print("leave_211:", res["leave_211"])
        for mk, d in res["by_mu"].items():
            print("mu", mk, "keep:", {k: d["keep"][k] for k in ("peak_0.78", "peak_0.72", "wide_0.72", "agn_0.78")})
            for Mv, row in d["table_6Gyr"].items():
                print("  ", Mv, row)
    elif part == "match":
        res = run_match()
        for k, v in res["cases"].items():
            print(k, "best", v["best"], "ranges", {t: (None if g is None else [round(g[0] / 1e-12, 2), round(g[1] / 1e-12, 2)]) for t, g in v["mu_range"].items()})
    elif part == "plot":
        print(plot_main(os.path.join(OUT, "e27_window.pdf")))
    elif part == "plot_maps":
        print(plot([("peak_0.78|old|crit|0.05", "(a) lose = reach the 211 critical spin + 0.05"),
                    ("peak_0.78|old|ff|0.15", "(b) lose = reach the free-field spin + 0.15")],
                   os.path.join(OUT, "e27_window_scan.pdf"),
                   suptitle="Can one f let GW241011 keep its spin and first-generation BHs lose theirs?"))


if __name__ == "__main__":
    main()
