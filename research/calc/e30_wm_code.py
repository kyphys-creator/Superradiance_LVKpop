"""E30(2026-11-29): Witte & Mummery(arXiv:2412.03655)の公開コードとの直接の比べ。

E29 で残った確かめ。公開コード https://github.com/SamWitte/Axion_SR の 2026-11-27 の版(コミット 5c1ffaf)を
Refs/code/Axion_SR に取得した(git に入れない。ライセンスの表示がないので、コードも表も写さない)。比べるのは次の二つ。

  rates : 公開コードの率の表と、このノートの率(どちらも f = M_pl、スピン 0.95)。
          - 自己相互作用の 74 過程(rate_sve/scattering_rates.tar.xz の *_LvrHc_.dat。列は alpha と、率 / mu)。
            このノートの率は kappa_hyd alpha^q [r+] (C_inf + C_H)(relcorr.py。q = 11 BH、7 共鳴、8 放出)。
          - 超放射の率(rate_sve/Eigs.zip の Imag_ergC_pos_nlm.npz。中身は npy で、(alpha, スピン, M Im omega))。
            このノートは多倍長の率 sr.gamma_mp_over_mu。
          - スピンへの依存(spin_table_v1.txt。R = [率(a)/率(0.95)] / [r+(a)/r+(0.95)] の自然対数)。
          - 公開コードにあって、このノートの 74 過程にない過程(8 準位の中で 4 つ)の大きさ。
  ratepts: 公開コードの今の設定(2026-11 からの補正つき)で計算し直した率の点(Refs/code/wm_ratepts/)と、このノートの率。
          作り方: Refs/code/Axion_SR/src で julia --project=../../wm_env Compute_rate_points.jl --S1 211 --S2 211 --S3 322 --S4 BH
                  --alpha_idx 8 --ang_method gl --out ../../wm_ratepts/211_211_322_BH.dat(1 点 24 秒・2.8 GB)。
  runs  : 公開コード(Julia。包みは e30_wm_shim.jl、環境は Refs/code/wm_env)で run_list の点を解く(Refs/code/wm_runs/、git に入れない)。
          既定のまま(n <= 5 の 20 準位と打ち切りの 7 準位、相対論的な率の表、重力波は非相対論、自己重力なし)。1 点 24 秒・2.1 GB。
  gwruns: 重力波の放出の扱いを変えた実行(--gw_model rel・off。gw_list の点)。
  evol  : 公開コードで解いたスピンの時間変化と、単体版の表(share/chi_sr8)。
  lvruns: 公開コードの解き手で、過程をこのノートの 8 準位(10 準位)に限った実行(lv_list の点)。lv で既定の解と比べる。
  n6runs・nmax6: 公開コードの N_max = 6(47 準位)の実行と、N_max = 5 の解との比べ。
  cover : 単体版の表が値を返さない年齢(印 3)を、公開コードが解けたかを数える(e30_evol.json から)。
  gw    : 2 段目(322 が育ってスピンが落ちる)の時刻を、公開コードの三つの重力波の扱いと、このノートの表で並べる。

準備(公開コードの表を取り出す。research/calc から):
  mkdir -p ../../Refs/code/wm_extract/rates8 ../../Refs/code/wm_extract/eigs
  tar -xJf ../../Refs/code/Axion_SR/src/rate_sve/scattering_rates.tar.xz -C ../../Refs/code/wm_extract/rates8 -T <8 準位の名前の一覧>
  unzip -o ../../Refs/code/Axion_SR/src/rate_sve/Eigs.zip -d ../../Refs/code/wm_extract/eigs
実行: cd research && ~/miniforge3/bin/python3 calc/e30_wm_code.py rates | ratepts | runs [並列の数] | gwruns [並列の数] | evol | gw
出力: calc/out/e30_rates.json、calc/out/e30_ratepts.json、calc/out/e30_evol.json、calc/out/e30_gw.json、calc/out/e30_levels.json、
      calc/out/e30_cover.json、calc/out/e30_nmax6.json
      (e30_rates・e30_ratepts は、公開コードの表の値そのものを除いた比とまとめ。値も入ったものは out/work/ の *_full.json)
"""
import glob
import json
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
warnings.simplefilter("ignore")
import relcorr  # noqa: E402
import sr  # noqa: E402

WM = os.path.join(HERE, "..", "..", "Refs", "code", "wm_extract")
WM_COMMIT = "5c1ffaf16a898f751bf9b3083b71c006eb30442e (2026-11-27)"
Q = {"BH": 11, "BHres": 7, "inf": 8}
LEVELS = ["211", "322", "411", "422", "433", "511", "533", "544"]


def rp(a):
    return 1.0 + np.sqrt(1.0 - a ** 2)


RAW_KEYS = ("wm", "wm_over_leading", "wm_over_alpha7_rp", "wm_over_alpha11_rp", "wm_lnR", "wm_table")


def strip_raw(o):
    """公開コードの表の値そのもの(ライセンスの表示がない)を除いた写し。比とまとめは残す。"""
    if isinstance(o, dict):
        return {k: strip_raw(v) for k, v in o.items() if k not in RAW_KEYS}
    if isinstance(o, list):
        return [strip_raw(v) for v in o]
    return o


def dump(res, name):
    """out/<name> には公開コードの表の値を除いたもの、out/work/<name> には全部(git に入れない)。"""
    os.makedirs(os.path.join(HERE, "out", "work"), exist_ok=True)
    with open(os.path.join(HERE, "out", "work", name.replace(".json", "_full.json")), "w") as fo:
        json.dump(res, fo, indent=1)
    with open(os.path.join(HERE, "out", name), "w") as fo:
        json.dump(strip_raw(res), fo, indent=1)


def stats(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return None
    return dict(n=int(len(x)), median=float(np.median(x)), min=float(x.min()), max=float(x.max()))


# ---------- 自己相互作用の率 ----------
def part_si():
    T = relcorr.load()
    C = relcorr.Corr(T)
    names = [str(s) for s in T["names"]]
    kinds = [str(k) for k in T["kinds"]]
    kap = T["kappa_hyd"]
    bands = (("0.03-0.10", 0.029, 0.10), ("0.10-0.20", 0.10, 0.20), ("0.20-0.30", 0.20, 0.30), ("0.30-0.38", 0.30, 0.38))
    procs = []
    for i, n in enumerate(names):
        ab, c = n.split("->")
        a_, b_ = ab.split("x")
        dest = "Inf" if kinds[i] == "inf" else "BH"
        fn = os.path.join(WM, "rates8", "%s_%s_%s_%s_LvrHc_.dat" % (a_, b_, c, dest))
        d = np.loadtxt(fn, ndmin=2)
        d = d[d[:, 1] != 0.0]
        rows = []
        for al, g in d:
            if al > T["alpha"][-1]:
                continue
            ci, ch = C(float(al), 0.95)
            pre = kap[i] * al ** Q[kinds[i]] * (rp(0.95) if kinds[i] != "inf" else 1.0)
            ours = pre * (ci[i] + ch[i])
            # 公開の表(2026-08-30 から 09-08 の計算)には、コードが 2026-11 から既定で入れる Klein-Gordon の規格化(kg_norm)が
            # 入っていない。コードの注記の近似式 Q_n = 1 + 3 alpha^2/(2 n^2)(束縛の準位ごと。率は Q_1 Q_2 Q_3 で割る)で見積もる。
            qkg = float(np.prod([1 + 1.5 * al ** 2 / int(lv[0]) ** 2 for lv in (a_, b_, c)]))
            rows.append([float(al), float(g), float(ours), float(ours / g), float(pre * ci[i] / g), float(g / (kap[i] * al ** Q[kinds[i]] * (rp(0.95) if kinds[i] != "inf" else 1.0))), float(ours / g * qkg)])
        r = np.array(rows)
        procs.append(dict(name=n, kind=kinds[i], kappa_hyd=float(kap[i]), alpha=r[:, 0].tolist(), wm=r[:, 1].tolist(), ours=r[:, 2].tolist(), ratio=r[:, 3].tolist(),
                          ratio_inf_part_only=r[:, 4].tolist(), wm_over_leading=r[:, 5].tolist(), ratio_with_kg_estimate=r[:, 6].tolist(),
                          by_band={b: stats(r[(r[:, 0] >= lo) & (r[:, 0] < hi), 3]) for b, lo, hi in bands}))
    summ = {}
    for k in ("BH", "BHres", "inf"):
        summ[k] = {}
        for b, lo, hi in bands:
            x = np.concatenate([np.array(p["ratio"])[(np.array(p["alpha"]) >= lo) & (np.array(p["alpha"]) < hi)] for p in procs if p["kind"] == k])
            s = stats(x)
            s["q05"], s["q95"] = float(np.quantile(x, 0.05)), float(np.quantile(x, 0.95))
            s["share_within_5pct"] = float(np.mean(np.abs(x - 1) < 0.05))
            s["share_within_20pct"] = float(np.mean(np.abs(x - 1) < 0.20))
            y = np.concatenate([np.array(p["ratio_with_kg_estimate"])[(np.array(p["alpha"]) >= lo) & (np.array(p["alpha"]) < hi)] for p in procs if p["kind"] == k])
            s["with_kg_estimate"] = dict(median=float(np.median(y)), min=float(y.min()), max=float(y.max()), q05=float(np.quantile(y, 0.05)), q95=float(np.quantile(y, 0.95)),
                                         share_within_5pct=float(np.mean(np.abs(y - 1) < 0.05)), share_within_20pct=float(np.mean(np.abs(y - 1) < 0.20)))
            summ[k][b] = s
    # 公開コードにあって、このノートにない過程(8 準位の中)
    have = set()
    for n in names:
        ab, c = n.split("->")
        a_, b_ = ab.split("x")
        have.add((a_, b_, c))
    extra = []
    for fn in sorted(glob.glob(os.path.join(WM, "rates8", "*_LvrHc_.dat"))):
        p = os.path.basename(fn).split("_")
        if (p[0], p[1], p[2]) in have:
            continue
        d = np.loadtxt(fn, ndmin=2)
        # 同じ始状態の、このノートにある過程でいちばん大きいものとの比
        same = [q for q in procs if q["name"].startswith("%sx%s->" % (p[0], p[1]))]
        rel = []
        for al, g in d:
            if not same:
                rel.append(None)
                continue
            big = max(float(np.interp(al, q["alpha"], q["wm"])) for q in same)
            rel.append(float(g / big) if big > 0 else None)
        extra.append(dict(name="%sx%s->%s (%s)" % (p[0], p[1], p[2], p[3]), alpha=d[:, 0].tolist(), wm=d[:, 1].tolist(), wm_over_alpha7_rp=(d[:, 1] / d[:, 0] ** 7 / rp(0.95)).tolist(),
                          wm_over_alpha11_rp=(d[:, 1] / d[:, 0] ** 11 / rp(0.95)).tolist(), relative_to_largest_same_initial=rel,
                          same_initial_in_ours=[q["name"] for q in same]))
    return dict(processes=procs, summary=summ, extra_in_wm=extra)


# ---------- スピンへの依存 ----------
def part_spin():
    T = relcorr.load()
    C = relcorr.Corr(T)
    names = [str(s) for s in T["names"]]
    kinds = [str(k) for k in T["kinds"]]
    fn = os.path.join(WM, "rates8", "spin_table_v1.txt")
    spins = None
    out = []
    want = {}
    for i, n in enumerate(names):
        ab, c = n.split("->")
        a_, b_ = ab.split("x")
        want[(a_, b_, c, "Inf" if kinds[i] == "inf" else "BH")] = i
    def key(s):
        return s.replace("-", "") if s.count("-") == 2 and len(s) <= 5 else s
    for ln in open(fn):
        p = ln.split()
        if not p:
            continue
        if p[0] == "#":
            if len(p) > 2 and p[1] == "spins":
                spins = np.array([float(x) for x in p[2:]])
            continue
        k = (key(p[0]), key(p[1]), key(p[2]), p[3])
        if k not in want:
            continue
        i = want[k]
        al = float(p[4])
        lnR = np.array([float(x) for x in p[6:6 + len(spins)]])
        ours = []
        c0 = sum(x[i] for x in C(al, 0.95))
        for s in spins:
            if s < T["chi"][0] or s > T["chi"][-1]:
                ours.append(np.nan)
                continue
            cs = sum(x[i] for x in C(al, float(s)))
            ours.append(np.log(cs / c0) if cs > 0 and c0 > 0 else np.nan)
        out.append(dict(name=names[i], kind=kinds[i], alpha=al, flag=int(p[5]), spins=spins.tolist(), wm_lnR=lnR.tolist(), ours_lnR=[None if not np.isfinite(x) else float(x) for x in ours]))
    # まとめ: R の比(ours / WM)をスピンごとに
    summ = {}
    for k in ("BH", "BHres", "inf"):
        for j, s in enumerate(spins):
            if s > 0.995 or s == 0.95:
                continue
            x = np.array([np.exp(r["ours_lnR"][j] - r["wm_lnR"][j]) for r in out if r["kind"] == k and r["ours_lnR"][j] is not None and r["alpha"] <= 0.3])
            if len(x):
                st = stats(x)
                st["share_within_5pct"] = float(np.mean(np.abs(x - 1) < 0.05))
                summ["%s|spin%.2f" % (k, s)] = st
    main = [r for r in out if r["name"] == "211x211->322"]
    return dict(n_rows=len(out), summary_alpha_le_0p3=summ, main_process=main)


# ---------- 超放射の率 ----------
def part_sr():
    out = {}
    for lv in LEVELS + ["311", "522"]:
        n, l, m = int(lv[0]), int(lv[1]), int(lv[2])
        v = np.load(os.path.join(WM, "eigs", "Imag_ergC_pos_%s.npz" % lv), allow_pickle=False)
        al, a, g = v[:, :, 0].ravel(), v[:, :, 1].ravel(), v[:, :, 2].ravel()
        ok = (g > 1e-90) & (a <= 0.995) & (al <= 0.5)
        rows = []
        for x, s, y in zip(al[ok], a[ok], g[ok]):
            try:
                o = float(x * sr.gamma_mp_over_mu(float(x), float(s), n, l, m))
            except Exception:
                continue
            if not np.isfinite(o) or o <= 0:
                continue
            # 臨界スピンの近くは率が 0 に向かうので、比は使わない(臨界から 0.03 以上うえだけ)
            ac = 4 * (x / m) / (1 + 4 * (x / m) ** 2)
            rows.append((x, s, y, o, o / y, s - ac))
        r = np.array(rows)
        far = r[r[:, 5] > 0.03]
        bands = {}
        for b, lo, hi in (("0.03-0.10", 0.029, 0.10), ("0.10-0.20", 0.10, 0.20), ("0.20-0.30", 0.20, 0.30), ("0.30-0.50", 0.30, 0.501)):
            x = far[(far[:, 0] >= lo) & (far[:, 0] < hi), 4]
            if len(x):
                st = stats(x)
                st["q05"], st["q95"] = float(np.quantile(x, 0.05)), float(np.quantile(x, 0.95))
                bands[b] = st
        out[lv] = dict(alpha_range=[float(al.min()), float(al.max())], spin_range=[float(a.min()), float(a.max())], n_compared=int(len(far)), by_band=bands)
        # このノートの多倍長の表の下端(rates_mp.ALPHA_LO)より下では解析式に切り替わる。そこでの比と、その alpha でこの準位が
        # 宇宙年齢(1.4e10 yr)のうちに何回 e 倍に育てるか(5 Msun、スピンについての最大、公開コードの率で)
        lo_edge = {"433": 0.10, "533": 0.10, "544": 0.22, "322": 0.03, "422": 0.03, "211": 0.004, "411": 0.015, "511": 0.015}.get(lv)
        if lo_edge is not None:
            below = far[far[:, 0] < lo_edge]
            if len(below):
                efold = 2.0 * r[r[:, 0] < lo_edge, 2].max() / (5.0 * 4.925490947e-6) * 1.4e10 * 3.15576e7
                out[lv]["below_our_table_edge"] = dict(edge=lo_edge, n=int(len(below)), ratio=stats(below[:, 4]), max_efolds_in_hubble_time_5Msun=float(efold))
    return out


# ---------- 公開コードの今の設定で計算し直した率の点 ----------
def part_ratepts():
    """Refs/code/wm_ratepts/<S1>_<S2>_<S3>_<S4>.dat: 公開コードの Compute_rate_points.jl --ang_method gl で計算した点
    (列は alpha、率、秒)。2026-11 からの既定の補正(kg_norm・inf_all_l・inf_wkb)が入り、角度の積分は Gauss-Legendre。
    公開の表(2026-08-30 から 09-08 の計算)と、このノートの率と並べる。スピンは 0.95。"""
    T = relcorr.load()
    C = relcorr.Corr(T)
    names = [str(s) for s in T["names"]]
    kinds = [str(k) for k in T["kinds"]]
    kap = T["kappa_hyd"]
    out = []
    for fn in sorted(glob.glob(os.path.join(WM, "..", "wm_ratepts", "*_*_*_*.dat"))):
        a_, b_, c, dest = os.path.basename(fn)[:-4].split("_")
        n = "%sx%s->%s" % (a_, b_, c)
        if n not in names:
            continue
        i = names.index(n)
        d = np.loadtxt(fn, ndmin=2)
        d = d[np.argsort(d[:, 0])]
        old = np.loadtxt(os.path.join(WM, "rates8", "%s_%s_%s_%s_LvrHc_.dat" % (a_, b_, c, dest)), ndmin=2)
        rows = []
        for al, g in d[:, :2]:
            if al > T["alpha"][-1]:
                continue
            ci, ch = C(float(al), 0.95)
            pre = kap[i] * al ** Q[kinds[i]] * (rp(0.95) if kinds[i] != "inf" else 1.0)
            ours = pre * (ci[i] + ch[i])
            k = int(np.argmin(np.abs(old[:, 0] - al)))
            go = float(old[k, 1]) if abs(old[k, 0] - al) < 1e-9 else None
            rows.append(dict(alpha=float(al), wm_now=float(g), wm_table=go, ours=float(ours), ours_over_now=float(ours / g), ours_over_table=None if go is None else float(ours / go),
                             now_over_table=None if go is None else float(g / go), now_over_leading=float(g / pre)))
        out.append(dict(name=n, kind=kinds[i], points=rows))
    return out


def main_ratepts():
    res = part_ratepts()
    for p in res:
        print("%-14s %-5s" % (p["name"], p["kind"]), " ".join("%.3f:%.3f(%s)" % (r["alpha"], r["ours_over_now"], "-" if r["ours_over_table"] is None else "%.2f" % r["ours_over_table"]) for r in p["points"]), flush=True)
    x = np.array([r["ours_over_now"] for p in res for r in p["points"]])
    kind = np.array([p["kind"] for p in res for r in p["points"]])
    summ = {}
    for k in ("BH", "BHres", "inf"):
        if (kind == k).any():
            y = x[kind == k]
            summ[k] = dict(n=int(len(y)), median=float(np.median(y)), min=float(y.min()), max=float(y.max()), share_within_2pct=float(np.mean(np.abs(y - 1) < 0.02)), share_within_5pct=float(np.mean(np.abs(y - 1) < 0.05)))
    print(json.dumps(summ))
    dump(dict(wm_commit=WM_COMMIT, summary=summ, channels=res), "e30_ratepts.json")


def main_rates():
    res = dict(wm_commit=WM_COMMIT)
    res["si"] = part_si()
    for k, v in res["si"]["summary"].items():
        print("SI", k, json.dumps(v), flush=True)
    res["spin"] = part_spin()
    print("SPIN", json.dumps(res["spin"]["summary_alpha_le_0p3"]), flush=True)
    res["sr"] = part_sr()
    for k, v in res["sr"].items():
        print("SR", k, json.dumps(v), flush=True)
    dump(res, "e30_rates.json")


# ---------- 公開コードでスピンの時間変化を解く ----------
RUNS = os.path.join(HERE, "..", "..", "Refs", "code", "wm_runs")
ENV = os.path.join(HERE, "..", "..", "Refs", "code", "wm_env")
GNEW = 7484169213.942707                # 公開コードの Core/constants.jl の G [1/(Msun eV)]。alpha = GNEW M mu
TAU_MAX = 1.4e10                        # yr


def run_list():
    """比べる点。M = 10 Msun(表は alpha・f・mu T でほぼ決まる)。E29 で確かめられなかった alpha >= 0.15 を中心に、
    確かめた範囲(alpha <= 0.13)も入れる。M = 30 の数点は質量への依存の確かめ。"""
    pts = []
    for alpha in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40):
        for lf in (12, 13, 14, 15, 16, 18):
            for c0 in (0.7, 0.9, 0.99):
                pts.append((10.0, c0, alpha, 10.0 ** lf, 5))
    for alpha in (0.15, 0.25):
        for lf in (13, 15):
            pts.append((30.0, 0.9, alpha, 10.0 ** lf, 5))
    # 表の上端の近く(公開コードにだけある 422x422->433 の過程が alpha >~ 0.44 で大きくなる)
    for lf in (13, 15, 18):
        for c0 in (0.9, 0.99):
            pts.append((10.0, c0, 0.48, 10.0 ** lf, 5))
    return pts


def tag(M, c0, alpha, f, nmax, gw="nonrel", rin=""):
    return "M%g_c%g_a%g_f%.0e_N%d" % (M, c0, alpha, f, nmax) + ("" if gw == "nonrel" else "_gw" + gw) + ("" if not rin else "_rin" + rin)


def lv_list():
    """準位の組の確かめ: 公開コードの解き手で、自己相互作用の過程をこのノートの 8 準位の 74 過程(または 10 準位の 155 過程)だけに
    する(--rate_input。公開コードの rate_sve/gen_custom_input.py で作った一覧。過程の数はこのノートと同じになる)。
    既定(n <= 5 の 20 準位と打ち切りの 7 準位、679 過程)との差が、準位の組の効き。"""
    pts = []
    for alpha in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40):
        for lf in (13, 15, 16):
            pts.append((10.0, 0.9, alpha, 10.0 ** lf, 5, "nonrel", "ours8"))
    for alpha in (0.15, 0.20):
        for lf in (13, 15, 16):
            pts.append((10.0, 0.9, alpha, 10.0 ** lf, 5, "nonrel", "ours10"))
    # 12 準位(このノートの 10 準位と 766・988)だけの過程: 既定の一覧(679 過程)のうち、三つの準位がどれも 12 準位に入る 166 過程
    # (rate_sve/load_rate_input_min_sub12.txt。作り方は E30 の追記)。27 準位の解と同じなら、残りの 15 準位は要らない
    for alpha in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40):
        for lf in (13, 15, 16):
            pts.append((10.0, 0.9, alpha, 10.0 ** lf, 5, "nonrel", "sub12"))
    return pts


LISTS = {"ours8": ["211", "322", "411", "422", "433", "511", "533", "544"],
         "ours10": ["211", "322", "411", "422", "433", "511", "533", "544", "311", "522"],
         "sub12": ["211", "322", "411", "422", "433", "511", "533", "544", "311", "522", "766", "988"]}


def gw_list():
    """重力波の放出の扱いを変えた確かめ(公開コードの --gw_model): rel は Teukolsky の表(rate_sve/gw_kerr_tables.zip、
    2026-11-22)、off は重力波なし。既定は nonrel(平らな時空の式)で、run_list の点と組にする。"""
    pts = []
    for alpha in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40):
        for lf in (18, 16, 14):
            for gw in ("rel", "off"):
                pts.append((10.0, 0.9, alpha, 10.0 ** lf, 5, gw))
    return pts


def one_run(pt, timeout=2400):
    import subprocess
    import time
    M, c0, alpha, f, nmax = pt[:5]
    gw = pt[5] if len(pt) > 5 else "nonrel"
    rin = pt[6] if len(pt) > 6 else ""
    d = os.path.join(RUNS, tag(*pt))
    if glob.glob(os.path.join(d, "Spin_*.dat")):
        return tag(*pt), "exists", 0.0
    os.makedirs(d, exist_ok=True)
    cmd = ["julia", "--project=" + ENV, os.path.join(HERE, "e30_wm_shim.jl"), "--MassBH", repr(M), "--SpinBH", repr(c0), "--f_a", "%.6e" % f, "--alpha", repr(alpha),
           "--Nmax", str(nmax), "--tau_max", "%.6e" % TAU_MAX, "--n_times", "3000", "--t_save_start", "1e-3", "--analytic_jac", "--gw_model", gw, "--outdir", os.path.abspath(d)]
    if rin:
        cmd += ["--rate_input", "load_rate_input_min_%s.txt" % rin]
    t0 = time.time()
    try:
        with open(os.path.join(d, "run.log"), "w") as fo:
            r = subprocess.run(cmd, stdout=fo, stderr=subprocess.STDOUT, timeout=timeout)
        st = "exit %d" % r.returncode
    except subprocess.TimeoutExpired:
        st = "timeout"
    return tag(*pt), st, time.time() - t0


def main_runs(nproc=6, which="main"):
    from concurrent.futures import ThreadPoolExecutor
    pts = {"main": run_list, "gw": gw_list, "lv": lv_list, "n6": n6_list}[which]()
    print(len(pts), "runs,", nproc, "at a time", flush=True)
    with ThreadPoolExecutor(nproc) as ex:
        for name, st, sec in ex.map(one_run, pts):
            print("%-28s %-8s %7.1f s" % (name, st, sec), flush=True)


# ---------- 公開コードの解と、単体版の表を比べる ----------
def _tcross(t, a, x):
    i = np.flatnonzero(a < x)
    if len(i) == 0 or i[0] == 0:
        return None
    i = int(i[0])
    if t[i - 1] <= 0:
        return None
    return float(np.exp(np.interp(x, [a[i], a[i - 1]], [np.log(t[i]), np.log(t[i - 1])])))


def main_evol():
    sys.path.insert(0, os.path.join(HERE, "..", "..", "share", "chi_sr8"))
    from chi_sr8 import ChiSR8
    model = ChiSR8(os.path.join(HERE, "..", "..", "share", "chi_sr8", "chi_sr8_tables.npz"))
    ours8 = {(2, 1, 1), (3, 2, 2), (4, 1, 1), (4, 2, 2), (4, 3, 3), (5, 1, 1), (5, 3, 3), (5, 4, 4)}
    rows = []
    for pt in run_list():
        M, c0, alpha, f, nmax = pt
        d = os.path.join(RUNS, tag(*pt))
        fs = glob.glob(os.path.join(d, "Spin_*.dat"))
        row = dict(tag=tag(*pt), M=M, chi0=c0, alpha=alpha, f=f, Nmax=nmax)
        if not fs:
            log = open(os.path.join(d, "run.log")).read() if os.path.exists(os.path.join(d, "run.log")) else ""
            row["status"] = "no output" + (" (error)" if "ERROR" in log else "")
            rows.append(row)
            continue
        base = os.path.basename(fs[0])[len("Spin_"):]
        t = np.loadtxt(os.path.join(d, "Time_" + base))
        a = np.loadtxt(os.path.join(d, "Spin_" + base))
        mb = np.loadtxt(os.path.join(d, "MassBH_" + base))
        modes = np.loadtxt(os.path.join(d, "Modes_" + base), ndmin=2)
        st = np.loadtxt(os.path.join(d, "States_" + base), ndmin=2)
        mu = alpha / (GNEW * M)
        row.update(status="ok", mu_eV=float(mu), t_end=float(t[-1]), complete=bool(t[-1] >= 0.999 * TAU_MAX), wm_final_spin=float(a[-1]), wm_final_mass=float(mb[-1]), n_saved=int(len(t)))
        # 同じ年齢でのスピン
        T = np.geomspace(1e-2, min(t[-1], TAU_MAX), 400)
        pos = t > 0
        aw = np.interp(np.log(T), np.log(t[pos]), a[pos], left=a[0])
        c, r = model(M, c0, T, mu, f)
        lo, hi, r2 = model.bounds(M, c0, T, mu, f)
        dchi = c - aw
        for name, sel in (("regime01", r <= 1), ("regime5", r == 5), ("regime3", r == 3)):
            if sel.any():
                k = int(np.argmax(np.abs(dchi) * sel))
                row[name] = dict(n=int(sel.sum()), max_abs_dchi=float(np.abs(dchi[sel]).max()), at_T=float(T[k]), ours=float(c[k]), wm=float(aw[k]),
                                 median_abs_dchi=float(np.median(np.abs(dchi[sel]))))
        row["ages"] = dict(T=[float(x) for x in T], wm=[round(float(x), 5) for x in aw], ours=[round(float(x), 5) for x in c], regime=[int(x) for x in r],
                           lo=[round(float(x), 5) for x in lo], hi=[round(float(x), 5) for x in hi])
        inside = (aw >= lo - 0.02) & (aw <= hi + 0.02)
        row["bounds"] = dict(share_wm_inside_pm0p02=float(inside.mean()), worst_below=float(np.max(lo - aw)), worst_above=float(np.max(aw - hi)))
        row["ours_final"] = dict(chi=float(c[-1]), regime=int(r[-1]), lo=float(lo[-1]), hi=float(hi[-1]))
        # 同じスピンに届く時間の比(表の印 0・1 の範囲だけ)
        Tf = np.geomspace(1e-2, min(t[-1], TAU_MAX), 6000)
        cf, rf = model(M, c0, Tf, mu, f)
        tr = []
        for x in np.arange(0.95, 0.04, -0.05):
            if x >= c0 - 0.01:
                continue
            tw = _tcross(t, a, x)
            i = np.flatnonzero(cf < x)
            to = None
            if len(i) and i[0] > 0 and rf[i[0]] <= 1 and rf[i[0] - 1] <= 1:
                to = float(np.exp(np.interp(x, [cf[i[0]], cf[i[0] - 1]], [np.log(Tf[i[0]]), np.log(Tf[i[0] - 1])])))
            if tw is not None and to is not None:
                tr.append([float(x), tw, to, to / tw])
        row["time_ratio"] = tr
        # 公開コードの準位の占有(雲の中の割合の最大)。このノートの 8 準位の外で大きいもの
        tot = st.sum(axis=0)
        big = tot > 1e-6 * tot.max()
        fr = {}
        for k in range(st.shape[0]):
            key = tuple(int(v) for v in modes[k, :3])
            fr["%d%d%d" % key] = float((st[k][big] / tot[big]).max())
        row["max_fraction_outside_our8"] = {k: v for k, v in sorted(fr.items(), key=lambda kv: -kv[1]) if (int(k[0]), int(k[1]), int(k[2])) not in ours8 and v > 1e-3}
        row["max_fraction_our8"] = {k: v for k, v in fr.items() if (int(k[0]), int(k[1]), int(k[2])) in ours8 and v > 1e-3}
        rows.append(row)
        tr_s = "-" if not tr else "%.2f-%.2f" % (min(x[3] for x in tr), max(x[3] for x in tr))
        print("%-26s wm_final %.3f ours %.3f(r%d) | r01 %s | r5 %s | r3 %s | t ratio %s | outside %s" % (
            row["tag"], a[-1], c[-1], r[-1], "%.3f" % row["regime01"]["max_abs_dchi"] if "regime01" in row else "-",
            "%.3f" % row["regime5"]["max_abs_dchi"] if "regime5" in row else "-", "%.3f" % row["regime3"]["max_abs_dchi"] if "regime3" in row else "-",
            tr_s, " ".join("%s:%.2f" % kv for kv in list(row["max_fraction_outside_our8"].items())[:3])), flush=True)
    # まとめ: 年齢ごとの差の分布を、alpha と f の組で
    summ = []
    for alpha in sorted(set(r["alpha"] for r in rows)):
        for name, sel in (("f<=1e15", lambda f: f <= 1.0001e15), ("f>=1e16", lambda f: f > 1.0001e15)):
            rr = [r for r in rows if r["alpha"] == alpha and r.get("status") == "ok" and sel(r["f"]) and r["M"] == 10.0]
            if not rr:
                continue
            d01, d5, n3, in3, nall, inall = [], [], 0, 0, 0, 0
            for r in rr:
                a = r["ages"]
                w, o, g, lo, hi = (np.array(a[k]) for k in ("wm", "ours", "regime", "lo", "hi"))
                d01.append(np.abs(o - w)[g <= 1])
                d5.append(np.abs(o - w)[g == 5])
                n3 += int((g == 3).sum())
                in3 += int(((w >= lo - 0.02) & (w <= hi + 0.02))[g == 3].sum())
                nall += len(w)
                inall += int(((w >= lo - 0.02) & (w <= hi + 0.02)).sum())
            d01 = np.concatenate(d01)
            d5 = np.concatenate(d5)
            e = dict(alpha=alpha, f_class=name, runs=len(rr), complete=int(sum(r["complete"] for r in rr)), min_t_end=float(min(r["t_end"] for r in rr)), ages=nall,
                     share_regime01=float(len(d01) / nall), share_regime5=float(len(d5) / nall), share_regime3=float(n3 / nall),
                     share_inside_bounds=float(inall / nall), share_regime3_inside_bounds=None if n3 == 0 else float(in3 / n3))
            if len(d01):
                e["regime01"] = dict(median=float(np.median(d01)), q95=float(np.quantile(d01, 0.95)), q99=float(np.quantile(d01, 0.99)), max=float(d01.max()),
                                     share_above_0p03=float(np.mean(d01 > 0.03)), share_above_0p1=float(np.mean(d01 > 0.1)))
            if len(d5):
                e["regime5"] = dict(median=float(np.median(d5)), q95=float(np.quantile(d5, 0.95)), max=float(d5.max()))
            summ.append(e)
            print("alpha %.2f %-8s runs %2d complete %2d min t_end %.2g | r01 %4.0f%% med %.4f q95 %.3f q99 %.3f max %.3f >0.03: %.1f%% >0.1: %.1f%% | r5 %4.0f%% max %s | r3 %4.0f%% inside %s | all inside %.1f%%" % (
                alpha, name, e["runs"], e["complete"], e["min_t_end"], 100 * e["share_regime01"], e.get("regime01", {}).get("median", np.nan), e.get("regime01", {}).get("q95", np.nan),
                e.get("regime01", {}).get("q99", np.nan), e.get("regime01", {}).get("max", np.nan), 100 * e.get("regime01", {}).get("share_above_0p03", np.nan),
                100 * e.get("regime01", {}).get("share_above_0p1", np.nan), 100 * e["share_regime5"], "-" if "regime5" not in e else "%.3f" % e["regime5"]["max"],
                100 * e["share_regime3"], "-" if e["share_regime3_inside_bounds"] is None else "%.0f%%" % (100 * e["share_regime3_inside_bounds"]), 100 * e["share_inside_bounds"]), flush=True)
    with open(os.path.join(HERE, "out", "e30_evol.json"), "w") as fo:
        json.dump(dict(wm_commit=WM_COMMIT, tau_max_yr=TAU_MAX, summary=summ, runs=rows), fo)


# ---------- 表に値のない年齢を、公開コードは解けたか ----------
def main_cover():
    """単体版の表が値を返さない年齢(印 3: 節の解が上限で止まった先。E25 の使えない範囲)を、公開コードが解けたかを数える。
    年齢は 1e-2 yr から 1.4e10 yr の対数の 400 点。公開コードが届いたのは t_end まで(打ち切り 4--8 分)。e30_evol.json を読む。"""
    sys.path.insert(0, os.path.join(HERE, "..", "..", "share", "chi_sr8"))
    from chi_sr8 import ChiSR8
    model = ChiSR8(os.path.join(HERE, "..", "..", "share", "chi_sr8", "chi_sr8_tables.npz"))
    ev = json.load(open(os.path.join(HERE, "out", "e30_evol.json")))
    T = np.geomspace(1e-2, TAU_MAX, 400)
    cells = {}
    for r in ev["runs"]:
        if r.get("status") != "ok" or r["M"] != 10.0:
            continue
        c, g = model(r["M"], r["chi0"], T, r["mu_eV"], r["f"])
        lo, hi, _ = model.bounds(r["M"], r["chi0"], T, r["mu_eV"], r["f"])
        no = g == 3
        reached = T <= r["t_end"] * 1.0000001
        a = r["ages"]
        g2 = np.array(a["regime"])
        w, l2, h2 = np.array(a["wm"]), np.array(a["lo"]), np.array(a["hi"])
        e = cells.setdefault((r["alpha"], r["f"]), dict(alpha=r["alpha"], f=r["f"], runs=0, wm_complete=0, ages=0, ours_no_value=0, no_value_wm_reached=0,
                                                         no_value_wm_not_reached=0, value_wm_not_reached=0, reached_no_value_inside=0, reached_no_value_n=0, ends=[]))
        e["runs"] += 1
        e["wm_complete"] += int(r["complete"])
        e["ages"] += len(T)
        e["ours_no_value"] += int(no.sum())
        e["no_value_wm_reached"] += int((no & reached).sum())
        e["no_value_wm_not_reached"] += int((no & ~reached).sum())
        e["value_wm_not_reached"] += int((~no & ~reached).sum())
        e["reached_no_value_n"] += int((g2 == 3).sum())
        e["reached_no_value_inside"] += int(((w >= l2 - 0.02) & (w <= h2 + 0.02))[g2 == 3].sum())
        e["ends"].append(dict(chi0=r["chi0"], wm_t_end=r["t_end"], wm_final=r["wm_final_spin"], ours_regime_at_1p4e10=int(g[-1]), ours_lo=float(lo[-1]), ours_hi=float(hi[-1]),
                              ours_no_value_from_yr=None if not no.any() else float(T[np.flatnonzero(no)[0]])))
    rows = [cells[k] for k in sorted(cells)]
    for e in rows:
        if e["ours_no_value"] == 0:
            continue
        print("alpha %.2f f %.0e | WM complete %d/%d | ours no value %4.1f%% of ages -> WM reached %5.1f%% of those | inside bounds %s | ends: %s" % (
            e["alpha"], e["f"], e["wm_complete"], e["runs"], 100 * e["ours_no_value"] / e["ages"], 100 * e["no_value_wm_reached"] / e["ours_no_value"],
            "-" if e["reached_no_value_n"] == 0 else "%.0f%%" % (100 * e["reached_no_value_inside"] / e["reached_no_value_n"]),
            "; ".join("c0 %.2f: WM %.3f at %.1e, ours r%d [%.2f, %.2f] from %s" % (x["chi0"], x["wm_final"], x["wm_t_end"], x["ours_regime_at_1p4e10"], x["ours_lo"], x["ours_hi"],
                      "-" if x["ours_no_value_from_yr"] is None else "%.1e" % x["ours_no_value_from_yr"]) for x in e["ends"])), flush=True)
    tot = dict(ours_no_value=sum(e["ours_no_value"] for e in rows), reached=sum(e["no_value_wm_reached"] for e in rows), ages=sum(e["ages"] for e in rows),
               value_wm_not_reached=sum(e["value_wm_not_reached"] for e in rows))
    print("total: ours no value %d of %d ages (%.1f%%); WM reached %d of those (%.1f%%); ours has a value but WM did not reach: %d (%.1f%%)" % (
        tot["ours_no_value"], tot["ages"], 100 * tot["ours_no_value"] / tot["ages"], tot["reached"], 100 * tot["reached"] / tot["ours_no_value"],
        tot["value_wm_not_reached"], 100 * tot["value_wm_not_reached"] / tot["ages"]))
    with open(os.path.join(HERE, "out", "e30_cover.json"), "w") as fo:
        json.dump(dict(wm_commit=WM_COMMIT, total=tot, cells=rows), fo, indent=1)


# ---------- 準位をさらに増やす(N_max = 6: 47 準位、3,235 過程)と解が変わるか ----------
def n6_list():
    return [(10.0, 0.9, a, 10.0 ** lf, 6) for a in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40) for lf in (13, 15, 16)]


def main_nmax6():
    """公開コードの N_max = 6 の解と N_max = 5 の解(run_list の同じ点)を比べる。N_max = 6 の実行は runs と同じ one_run で作る
    (python3 calc/e30_wm_code.py n6runs)。率の表は load_rate_input_Nmax_6.txt の 3,235 過程を rate_sve に取り出しておく。"""
    n5 = set((n, l, m) for n in range(1, 6) for l in range(1, n) for m in range(1, l + 1)) | {(7, 6, 2), (7, 6, 4), (7, 6, 6), (9, 8, 2), (9, 8, 4), (9, 8, 6), (9, 8, 8)}
    rows = []
    for pt in n6_list():
        M, c0, a, f, _ = pt
        r6 = _load_run(pt)
        r5 = _load_run((M, c0, a, f, 5))
        if r6 is None or r5 is None:
            rows.append(dict(alpha=a, f=f, status="missing"))
            continue
        tmax = min(r6[0][-1], r5[0][-1])
        T = np.geomspace(1e-2, tmax, 400)
        a6 = np.interp(np.log(T), np.log(r6[0][r6[0] > 0]), r6[1][r6[0] > 0], left=r6[1][0])
        a5 = np.interp(np.log(T), np.log(r5[0][r5[0] > 0]), r5[1][r5[0] > 0], left=r5[1][0])
        k = int(np.argmax(np.abs(a6 - a5)))
        d = os.path.join(RUNS, tag(*pt))
        b = os.path.basename(glob.glob(os.path.join(d, "Spin_*.dat"))[0])[5:]
        md = np.loadtxt(os.path.join(d, "Modes_" + b), ndmin=2)
        stt = np.loadtxt(os.path.join(d, "States_" + b), ndmin=2)
        tot = stt.sum(axis=0)
        big = tot > 1e-6 * tot.max()
        out = {}
        for kk in range(stt.shape[0]):
            lev = tuple(int(v) for v in md[kk, :3])
            if lev not in n5:
                out["%d-%d-%d" % lev] = float((stt[kk][big] / tot[big]).max())
        top = sorted(out.items(), key=lambda kv: -kv[1])[:4]
        rows.append(dict(alpha=a, f=f, status="ok", levels6=int(stt.shape[0]), t_common_end=float(tmax), max_abs_dchi=float(np.abs(a6 - a5).max()), at_T=float(T[k]),
                         n5_there=float(a5[k]), n6_there=float(a6[k]), end5=float(a5[-1]), end6=float(a6[-1]), top_new_levels=top))
        print("a %.2f f %.0e | common t_end %.2e | N6 vs N5 max %.4f at T %.2e (N5 %.4f N6 %.4f) | end N5 %.4f N6 %.4f | new levels: %s" % (
            a, f, tmax, rows[-1]["max_abs_dchi"], T[k], a5[k], a6[k], a5[-1], a6[-1], " ".join("%s %.2g" % kv for kv in top)), flush=True)
    ok = [r for r in rows if r["status"] == "ok"]
    x = np.array([r["max_abs_dchi"] for r in ok])
    print("points %d; max |dchi| <= 0.001: %d; largest: %s" % (len(ok), int((x <= 0.001).sum()), ", ".join("%.4f" % v for v in sorted(x)[-3:])))
    with open(os.path.join(HERE, "out", "e30_nmax6.json"), "w") as fo:
        json.dump(dict(wm_commit=WM_COMMIT, rows=rows), fo, indent=1)


# ---------- 重力波の放出の扱いへの感度 ----------
def _load_run(pt):
    d = os.path.join(RUNS, tag(*pt))
    fs = glob.glob(os.path.join(d, "Spin_*.dat"))
    if not fs:
        return None
    base = os.path.basename(fs[0])[len("Spin_"):]
    return np.loadtxt(os.path.join(d, "Time_" + base)), np.loadtxt(os.path.join(d, "Spin_" + base))


def main_gw():
    """スピンが決まった値を下回る時刻を、公開コードの三つの重力波の扱い(nonrel・rel・off)と、このノートの表(BGLS の Table IV の
    主要項の 3 過程)で並べる。表の時刻は印によらず値(印 3 は上の端)から読み、印を添える。"""
    sys.path.insert(0, os.path.join(HERE, "..", "..", "share", "chi_sr8"))
    from chi_sr8 import ChiSR8
    model = ChiSR8(os.path.join(HERE, "..", "..", "share", "chi_sr8", "chi_sr8_tables.npz"))
    rows = []
    for M, c0, alpha, f, nmax, _ in gw_list()[::2]:
        mu = alpha / (GNEW * M)
        runs = {gw: _load_run((M, c0, alpha, f, nmax, gw)) for gw in ("nonrel", "rel", "off")}
        Tf = np.geomspace(1e-2, TAU_MAX, 8000)
        cf, rf = model(M, c0, Tf, mu, f)
        # 211 の臨界(1 段目の底)と 322 の臨界(2 段目の底)のまん中のスピンを下回る時刻 = 2 段目が落ちる時刻
        c1 = float(model.chic(alpha, 1))
        c2 = float(model.chic(alpha, 2))
        row = dict(M=M, chi0=c0, alpha=alpha, f=f, chic1=c1, chic2=c2, final={}, t_first={}, t_second={}, t_end={})
        x1 = 0.5 * (c0 + c1) if c0 > c1 else None
        x2 = 0.5 * (min(c0, c1) + c2)
        for gw, r in runs.items():
            if r is None:
                continue
            t, a = r
            row["final"][gw] = float(a[-1])
            row["t_end"][gw] = float(t[-1])
            row["t_first"][gw] = None if x1 is None else _tcross(t, a, x1)
            row["t_second"][gw] = _tcross(t, a, x2)
        row["final"]["ours"] = float(cf[-1])
        row["final_regime_ours"] = int(rf[-1])
        for key, x in (("t_first", x1), ("t_second", x2)):
            if x is None:
                row[key]["ours"] = None
                continue
            i = np.flatnonzero(cf < x)
            if len(i) and i[0] > 0:
                row[key]["ours"] = float(np.exp(np.interp(x, [cf[i[0]], cf[i[0] - 1]], [np.log(Tf[i[0]]), np.log(Tf[i[0] - 1])])))
                row[key + "_regime_ours"] = int(rf[i[0]])
            else:
                row[key]["ours"] = None
        rows.append(row)
        fmt = lambda v: "   -    " if v is None else "%8.3g" % v
        print("a %.2f f %.0e | 2nd drop: nonrel %s rel %s off %s ours %s (r%s) | final: %s" % (
            alpha, f, fmt(row["t_second"].get("nonrel")), fmt(row["t_second"].get("rel")), fmt(row["t_second"].get("off")), fmt(row["t_second"].get("ours")),
            row.get("t_second_regime_ours", "-"), " ".join("%s %.3f" % kv for kv in row["final"].items())), flush=True)
    with open(os.path.join(HERE, "out", "e30_gw.json"), "w") as fo:
        json.dump(dict(wm_commit=WM_COMMIT, rows=rows), fo, indent=1)


# ---------- 準位の組への感度 ----------
def main_lv():
    """同じ解き手(公開コード)で、過程を 8 準位(または 10 準位)に限った解と、既定の解を比べる。このノートの表の値も並べる。"""
    sys.path.insert(0, os.path.join(HERE, "..", "..", "share", "chi_sr8"))
    from chi_sr8 import ChiSR8
    model = ChiSR8(os.path.join(HERE, "..", "..", "share", "chi_sr8", "chi_sr8_tables.npz"))
    rows = []
    for pt in lv_list():
        M, c0, alpha, f, nmax, gw, rin = pt
        full = _load_run((M, c0, alpha, f, nmax))
        sub = _load_run(pt)
        row = dict(alpha=alpha, f=f, chi0=c0, levels=rin)
        if full is None or sub is None:
            row["status"] = "missing"
            rows.append(row)
            continue
        mu = alpha / (GNEW * M)
        tmax = min(full[0][-1], sub[0][-1])
        T = np.geomspace(1e-2, tmax, 400)
        af = np.interp(np.log(T), np.log(full[0][full[0] > 0]), full[1][full[0] > 0], left=full[1][0])
        asb = np.interp(np.log(T), np.log(sub[0][sub[0] > 0]), sub[1][sub[0] > 0], left=sub[1][0])
        c, r = model(M, c0, T, mu, f)
        k = int(np.argmax(np.abs(af - asb)))
        ok = r <= 1
        d_sub = os.path.join(RUNS, tag(*pt))
        fsub = glob.glob(os.path.join(d_sub, "Spin_*.dat"))[0]
        base_sub = os.path.basename(fsub)[len("Spin_"):]
        md = np.loadtxt(os.path.join(d_sub, "Modes_" + base_sub), ndmin=2)
        st = np.loadtxt(os.path.join(d_sub, "States_" + base_sub), ndmin=2)
        tot = st.sum(axis=0)
        big = tot > 1e-6 * tot.max()
        outside = {}
        for kk in range(st.shape[0]):
            nm = "%d%d%d" % tuple(int(v) for v in md[kk, :3])
            if nm not in LISTS[rin]:
                outside[nm] = float((st[kk][big] / tot[big]).max())
        worst = max(outside, key=outside.get) if outside else None
        row["max_fraction_of_levels_without_channels"] = dict(level=worst, fraction=outside.get(worst, 0.0))
        row.update(status="ok", t_common_end=float(tmax), t_end_full=float(full[0][-1]), t_end_sub=float(sub[0][-1]), max_abs_dchi_sub_vs_full=float(np.abs(af - asb).max()), at_T=float(T[k]),
                   full_there=float(af[k]), sub_there=float(asb[k]), final_full=float(af[-1]), final_sub=float(asb[-1]), ours_at_common_end=float(c[-1]), ours_regime_at_common_end=int(r[-1]),
                   max_abs_dchi_ours_vs_full_r01=float(np.abs(c - af)[ok].max()) if ok.any() else None, max_abs_dchi_ours_vs_sub_r01=float(np.abs(c - asb)[ok].max()) if ok.any() else None)
        rows.append(row)
        print("a %.2f f %.0e %-6s common t_end %.3g | sub vs full max %.3f at T %.3g (full %.3f sub %.3f) | end: full %.3f sub %.3f ours %.3f(r%d) | ours r01: vs full %s vs sub %s" % (
            alpha, f, rin, tmax, row["max_abs_dchi_sub_vs_full"], row["at_T"], row["full_there"], row["sub_there"], af[-1], asb[-1], c[-1], r[-1],
            "-" if not ok.any() else "%.3f" % row["max_abs_dchi_ours_vs_full_r01"], "-" if not ok.any() else "%.3f" % row["max_abs_dchi_ours_vs_sub_r01"]),
              "| uncoupled max: %s %.2g" % (worst, outside.get(worst, 0.0)), flush=True)
    with open(os.path.join(HERE, "out", "e30_levels.json"), "w") as fo:
        json.dump(dict(wm_commit=WM_COMMIT, rows=rows), fo, indent=1)


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "rates"
    if part == "rates":
        main_rates()
    elif part == "ratepts":
        main_ratepts()
    elif part == "runs":
        main_runs(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
    elif part == "gwruns":
        main_runs(int(sys.argv[2]) if len(sys.argv) > 2 else 6, which="gw")
    elif part == "lvruns":
        main_runs(int(sys.argv[2]) if len(sys.argv) > 2 else 6, which="lv")
    elif part == "gw":
        main_gw()
    elif part == "lv":
        main_lv()
    elif part == "n6runs":
        main_runs(int(sys.argv[2]) if len(sys.argv) > 2 else 6, which="n6")
    elif part == "nmax6":
        main_nmax6()
    elif part == "cover":
        main_cover()
    elif part == "evol":
        main_evol()
    else:
        raise SystemExit("part: rates | ratepts | runs | gwruns | lvruns | n6runs | evol | gw | lv | cover | nmax6")
