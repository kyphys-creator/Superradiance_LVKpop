"""E32(2026-11-29〜): 準位 766・988 を運動論に正式に足す(ユーザー指示「準位 766 と 988 を運動論に正式に足して、止まった節を作り直す」)。

E31 で、このノートの 8 準位(10 準位)に 766(433 どうしが作る準位)がないと、433 を抑える過程がなく雲が暴れて解き手が止まる
ことが分かった。766 と 988(544 どうしが作る準位)を足す。やり方は 311・522 を足したとき(e24_outside.py)と同じ。

  procs  : 12 準位(8 準位 + 311・522 + 766・988)のあいだの過程のうち、766 か 988 が関わるものを、kinn と同じ規則(hyd.py の
           主要項で 0 でないもの全部)で拾う。出力 out/e32_procs.json。
  corr   : その過程の相対論的な補正 C(alpha, chi) を、relcorr.py と同じ方法(relrates.point、Kerr 時空の Green 関数)で、
           relcorr の格子の alpha >= 0.05(95 x 11 = 1,045 点)で解く。766・988 の根は倍精度の Leaver で alpha = 0.01 から追う
           (e24_outside._roots_track)。311・522 の根は e24_corr_311/522.npz のもの。出力 out/e32_corr_tr.npz。
  system : 運動論の系。"8t" = 8 準位 + 766・988(311・522 の過程は入らない)、"10t" = 10 準位 + 766・988。
           766・988 の超放射の率は解析式(sr.gamma_over_mu)。値の表の範囲(alpha <= 0.5)では、宇宙年齢のうちの e-fold が
           1 よりずっと小さい(part srcheck)ので、多倍長の表は作らない。重力波の過程は足さない(ほかの励起準位と同じ)。
  srcheck: 766・988 の超放射の率の大きさ(解析式と、公開コードの表 Refs/code/wm_extract/eigs があればそれ)。
  check  : 新しい系の確かめ(保存則、補正の alpha -> 0 の切片)。
  point  : 一つの点を解く(e31_stall.py と同じ出力の形。out/work/e32/)。
  nodes  : 節の見本を解く。stalled = 止まった節 40 個を新しい系で。solved = 止まっていない節 48 個を古い系と新しい系で。
  nodes_eval: その結果を、表の今の値・公開コードの解・古い系の解と比べる。
  wmnodes: 止まった節の見本(sample_stalled の 40 節)を、公開コード(27 準位)で解く(Refs/code/wm_runs_nodes/)。

実行: cd research && ~/miniforge3/bin/python3 calc/e32_trunc.py <部分> [引数]
出力: out/e32_procs.json、out/e32_corr_tr.npz、out/e32.json(部分ごとに書き足す)
"""
import json
import os
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kinn  # noqa: E402
import sr  # noqa: E402

OUT = os.path.join(HERE, "out")
TR = [(7, 6, 6), (9, 8, 8)]
L8 = [tuple(l) for l in kinn.LEVELS8]
X_LEVELS = [(3, 1, 1), (5, 2, 2)]
L10 = L8 + X_LEVELS
L12 = L10 + TR
A_MIN = 0.05


def name(lv):
    return "%d%d%d" % tuple(lv)


def save_part(key, val):
    path = os.path.join(OUT, "e32.json")
    d = json.load(open(path)) if os.path.exists(path) else {}
    d[key] = val
    json.dump(d, open(path, "w"), indent=1)


# ---------- procs ----------
def tr_triples():
    """12 準位の (i, j, k)(i <= j は並びの順、k は i・j と違う)のうち、766 か 988 が入るもの。"""
    out = []
    for ia, a in enumerate(L12):
        for b in L12[ia:]:
            for c in L12:
                if c in (a, b):
                    continue
                if a in TR or b in TR or c in TR:
                    out.append((a, b, c))
    return out


def part_procs(nproc=12):
    from multiprocessing import Pool
    todo = tr_triples()
    t0 = time.time()
    with Pool(nproc) as p:
        res = p.map(kinn._proc_job, todo, chunksize=1)
    keep = []
    for (i, j, k), kap, kind, n in res:
        if kind is not None and kap != 0:
            keep.append(dict(i=name(i), j=name(j), k=name(k), kappa=kap, kind=kind, res_n=n))
    json.dump(keep, open(os.path.join(OUT, "e32_procs.json"), "w"), indent=1)
    x = lambda p: any(s in ("311", "522") for s in (p["i"], p["j"], p["k"]))   # noqa: E731
    summ = dict(triples=len(todo), nonzero=len(keep), without_311_522=sum(not x(p) for p in keep),
                kinds={k: sum(p["kind"] == k for p in keep) for k in ("BH", "BHres", "inf")},
                with_766=sum("766" in (p["i"], p["j"], p["k"]) for p in keep), with_988=sum("988" in (p["i"], p["j"], p["k"]) for p in keep),
                largest=[dict(name="%sx%s->%s" % (p["i"], p["j"], p["k"]), kind=p["kind"], kappa=p["kappa"]) for p in sorted(keep, key=lambda p: -abs(p["kappa"]))[:12]],
                secs=time.time() - t0)
    save_part("procs", summ)
    print(json.dumps(summ, indent=1), flush=True)


def load_procs():
    d = json.load(open(os.path.join(OUT, "e32_procs.json")))
    L = lambda s: (int(s[0]), int(s[1]), int(s[2]))   # noqa: E731
    return [dict(p, i=L(p["i"]), j=L(p["j"]), k=L(p["k"])) for p in d]


def pname(p):
    return f"{name(p['i'])}x{name(p['j'])}->{name(p['k'])}"


# ---------- corr ----------
def _corr_job(args):
    import relrates
    warnings.simplefilter("ignore")
    q, ic, a, c, omegas, plist = args
    t0 = time.time()
    try:
        res, _ = relrates.point(a, c, plist, omegas)
    except Exception as e:                                 # noqa: BLE001
        return q, ic, None, time.time() - t0, repr(e)[:200]
    return q, ic, res, time.time() - t0, ""


def _grid():
    import relcorr
    T8 = relcorr.load()
    ias = np.flatnonzero(T8["alpha"] >= A_MIN - 1e-12)
    return T8, ias, T8["alpha"][ias], T8["chi"]


PRIO = ((0.128, 0.162), (0.222, 0.262), (0.162, 0.222), (0.262, 1.0))    # 先に解く alpha の帯(E31 の 2 点のまわり、止まった節のある alpha)


def part_corr(nproc=12, limit=None, only=None):
    """only = (ia, ic) の一覧なら、その点だけ解いて時間を測る(保存しない)。
    解く順は PRIO の帯の順(同じ帯の中は alpha の小さい順)。結果は順によらない。"""
    import e24_outside as E24
    from multiprocessing import Pool
    T8, ias, A, C = _grid()
    P = load_procs()
    plist = [(p["i"], p["j"], p["k"]) for p in P]
    shape = (len(A), len(C), len(P))
    st = dict(C_inf=np.full(shape, np.nan), C_H=np.full(shape, np.nan), tau_X=np.full(shape, np.nan), omegaX=np.full(shape, np.nan),
              note=np.zeros(shape, np.int8), done=np.zeros(shape[:2], bool), root_ok=np.zeros(shape[:2] + (len(TR),), bool),
              sec=np.full(shape[:2], np.nan), omT=np.full(shape[:2] + (len(TR),), np.nan + 0j))
    path = os.path.join(OUT, "e32_corr_tr.npz")
    if os.path.exists(path) and only is None:
        z = np.load(path)
        if z["C_inf"].shape == shape:
            st = {k: z[k] for k in st}
    names = np.array([pname(p) for p in P])
    kinds = np.array([p["kind"] for p in P])
    kap = np.array([p["kappa"] for p in P])
    pw = np.array([kinn.POW[p["kind"]] for p in P])
    bh = kinds != "inf"
    # 766・988 の根(chi の列ごとに alpha = 0.01 から追う)
    a_track = np.concatenate([np.geomspace(0.01, A[0], 12)[:-1], A])
    t0 = time.time()
    for it, lv in enumerate(TR):
        if st["root_ok"][:, :, it].all():
            continue
        with Pool(min(nproc, len(C))) as pool:
            for c, om, ok in pool.imap_unordered(E24._roots_track, [(float(c), a_track, lv) for c in C]):
                ic = int(np.argmin(np.abs(C - c)))
                st["omT"][:, ic, it], st["root_ok"][:, ic, it] = om[-len(A):], ok[-len(A):]
        print(f"roots of {name(lv)}: {time.time() - t0:.0f}s, failed {int((~st['root_ok'][:, :, it]).sum())} of {st['root_ok'][:, :, it].size}", flush=True)
    # 311・522 の根は E24 の補正の表から(同じ格子)
    omx = {}
    for X in X_LEVELS:
        z = np.load(os.path.join(OUT, "e24_corr_%s.npz" % name(X)))
        assert np.allclose(z["alpha"], A) and np.allclose(z["chi"], C)
        omx[X] = (z["omX"], z["root_ok"][:, :, 0])

    def omegas_at(q, ia, ic):
        om = {lv: complex(T8["om"][ia, ic][v]) for v, lv in enumerate(L8)}
        for X in X_LEVELS:
            om[X] = complex(omx[X][0][q, ic])
        for it, lv in enumerate(TR):
            om[lv] = complex(st["omT"][q, ic, it])
        return om

    def ok_at(q, ia, ic):
        return bool(st["root_ok"][q, ic].all() and T8["root_ok"][ia, ic].all() and all(omx[X][1][q, ic] for X in X_LEVELS))

    pts = [(q, ic) for q in range(len(A)) for ic in range(len(C))] if only is None else list(only)
    jobs = [(q, ic, float(A[q]), float(C[ic]), omegas_at(q, ias[q], ic), plist) for q, ic in pts if (only is not None or not st["done"][q, ic]) and ok_at(q, ias[q], ic)]
    if only is None:
        band = lambda a: next((b for b, (lo, hi) in enumerate(PRIO) if lo <= a < hi), len(PRIO))
        jobs.sort(key=lambda j: (band(j[2]), j[0], j[1]))
    if limit:
        jobs = jobs[:limit]
    print(f"corr: {len(P)} processes, {len(jobs)} points, {nproc} workers", flush=True)

    def save():
        np.savez(path + ".tmp.npz", alpha=A, chi=C, names=names, kinds=kinds, kappa_hyd=kap, **st)
        os.replace(path + ".tmp.npz", path)

    t0 = time.time()
    nd, nerr = 0, 0
    with Pool(nproc) as pool:
        for q, ic, res, sec, err in pool.imap_unordered(_corr_job, jobs, chunksize=1):
            a, c = A[q], C[ic]
            st["sec"][q, ic] = sec
            if res is not None:
                rp = 1 + np.sqrt(1 - c * c)
                norm = kap * a ** (pw - 3) * np.where(bh, rp, 1.0)
                for r_i, r in enumerate(res):
                    st["C_inf"][q, ic, r_i] = r["G_inf"] / norm[r_i]
                    st["C_H"][q, ic, r_i] = r["G_h"] / norm[r_i]
                    st["tau_X"][q, ic, r_i] = r["tau_X"]
                    st["omegaX"][q, ic, r_i] = r["omegaX"]
                    note = r["note"]
                    st["note"][q, ic, r_i] = 3 if note.startswith("error") else (2 if note == "near threshold" else 0)
                st["done"][q, ic] = True
            else:
                nerr += 1
                print(f"point alpha {a:.4f} chi {c:.3f} failed: {err}", flush=True)
            nd += 1
            if only is not None:
                tot = st["C_inf"][q, ic] + st["C_H"][q, ic]
                print(f"alpha {a:.4f} chi {c:.3f}: {sec:.0f} s; C (first 8): " + " ".join("%s %.3f" % (names[i], tot[i]) for i in range(min(8, len(P)))), flush=True)
            elif nd % 20 == 0 or nd == len(jobs):
                save()
                el = time.time() - t0
                print(f"{int(st['done'].sum())}/{st['done'].size} points, {el:.0f}s, ~{el / nd * (len(jobs) - nd) / 60:.0f} min left", flush=True)
    if only is None:
        save()
        out = dict(n_points=int(st["done"].size), n_done=int(st["done"].sum()), n_proc=len(P), n_failed_points=nerr, n_error=int((st["note"] == 3).sum()),
                   n_near_threshold=int((st["note"] == 2).sum()), median_sec=float(np.nanmedian(st["sec"])), secs=time.time() - t0)
        save_part("corr", out)
        print(json.dumps(out), flush=True)
    return st


ARANGE = None          # 表が途中のときの試し用: (lo, hi) なら、alpha がこの範囲の行だけで補間する(行は全部解けていること)
if os.environ.get("E32_ARANGE"):                           # 環境変数 E32_ARANGE=lo,hi でも渡せる(並列の子にも伝わる)
    ARANGE = tuple(float(x) for x in os.environ["E32_ARANGE"].split(","))


def load_corr(sel=None):
    """補正の表を relcorr.Corr で引く。sel は使う過程の印(名前の並びは e32_procs.json と同じ)。"""
    import relcorr
    P = load_procs()
    z = np.load(os.path.join(OUT, "e32_corr_tr.npz"))
    assert [str(s) for s in z["names"]] == [pname(p) for p in P]
    sel = np.ones(len(P), bool) if sel is None else np.asarray(sel, bool)
    rows = np.ones(len(z["alpha"]), bool) if ARANGE is None else (z["alpha"] >= ARANGE[0]) & (z["alpha"] <= ARANGE[1])
    if not z["done"][rows].all():
        raise RuntimeError("補正の表がまだ途中: %d / %d 点" % (int(z["done"][rows].sum()), int(z["done"][rows].size)))
    T = {k: z[k][rows][..., sel] for k in ("C_inf", "C_H", "tau_X", "omegaX")}
    T.update(alpha=z["alpha"][rows], chi=z["chi"], names=z["names"][sel], kinds=z["kinds"][sel])
    return relcorr.Corr(T), [p for p, s in zip(P, sel) if s]


# ---------- system ----------
_SYS = {}


def sr_rate(alpha, chi, levels):
    """超放射の率 / mu(占有数の率)。766・988 は解析式、ほかは多倍長の表(kinn.sr_default と同じ)。"""
    return np.array([sr.gamma_over_mu(alpha, chi, *lev, sr.NORM_N) if tuple(lev) in TR else sr.gamma_mp_over_mu(alpha, chi, *lev, sr.NORM_N) for lev in levels])


WM5 = {((4, 3, 3), (4, 3, 3), (7, 6, 6), "BH"), ((5, 3, 3), (5, 3, 3), (7, 6, 6), "BH"), ((5, 4, 4), (5, 4, 4), (9, 8, 8), "BH"),
       ((7, 6, 6), (7, 6, 6), (4, 3, 3), "inf"), ((9, 8, 8), (9, 8, 8), (5, 4, 4), "inf")}     # 公開コードが 766・988 について持つ 5 過程


def system(kind="10t"):
    """"8t": 8 準位 + 766・988。"10t": 10 準位(8 準位 + 311・522)+ 766・988。補正は本番の表に、766・988 の過程の表を並べる。
    "8w"・"10w" は切り分け用: 766・988 の過程を、公開コードが持つ 5 過程(WM5)だけにしたもの。"""
    if kind in _SYS:
        return _SYS[kind]
    import e24_outside as E24
    import relcorr
    P = load_procs()
    has_x = np.array([any(lv in X_LEVELS for lv in (p["i"], p["j"], p["k"])) for p in P])
    use = np.ones(len(P), bool)
    if kind.endswith("w"):
        use = np.array([(p["i"], p["j"], p["k"], "inf" if p["kind"] == "inf" else "BH") in WM5 for p in P])
        assert use.sum() == len(WM5), use.sum()
    if kind[:-1] == "8":
        levels = L8 + TR
        procs = [dict(p) for p in kinn.process_table()]
        ctr, ptr = load_corr(~has_x & use)
        parts = [relcorr.Corr(relcorr.load()), ctr]
    elif kind[:-1] == "10":
        levels = L10 + TR
        s10 = E24.system10full()
        procs = [dict(p) for p in s10.procs]
        ctr, ptr = load_corr(use)
        parts = list(s10.corr.parts) + [ctr]
    else:
        raise ValueError(kind)
    for p in ptr:
        procs.append(dict(i=levels.index(p["i"]), j=levels.index(p["j"]), k=levels.index(p["k"]), kappa=p["kappa"], kind=p["kind"], res_n=p["res_n"]))
    _SYS[kind] = kinn.System(levels, procs, sr_rate=sr_rate, corr=E24.CombinedCorr(parts))
    return _SYS[kind]


# ---------- A 安定な解法(Radau) ----------
# 766・988 の過程を全部入れた系は、解がなめらかで線形に安定でも、弱くしか減衰しない速い振動(211 の周期 数十年、766 の周期
# 数万年。減衰はその 30--1000 周期)をもつ。kinn の LSODA は、硬い側で次数 5 までの BDF を使う。次数 3 以上の BDF は虚軸の
# 近くが安定でなく、振動を一つずつ追うので、上限に達して止まる。Radau IIA(5 次、A 安定で L 安定)は、大きな歩みのまま振動を
# 減衰させて、なめらかな解を追う。なめらかな解が本当に安定かは、解に沿ったヤコビアンの固有値で確かめる(stability)。
RADAU_RTOL = (1e-6, 1e-8)          # 既定と、確かめの細かい設定
FLOOR_DEPTH = 7.0                  # 空の準位の床: ln n をこれより下(量子 1 個の ln n_q から測る)へ行かせない(evolve_radau の f)
FLOOR_S = 0.5                      # 床のなめらかさ(ln n の幅)
OSC_GROW = 3.0                     # 振動する固有値の実部 x 年齢がこれを越えたら、なめらかな解は安定でないとみる
CUT_UNSTABLE = False               # True なら、安定でない年齢より先を有効にしない。False は印(first_unstable)を残すだけ


def evolve_radau(sysN, M0, chi0, mu_eV, f_gev, T_yr, t_eval_yr, rtol=1e-6, max_nfev=3000000, gw=True, y0=None, t0_yr=0.0, inf_off=False):
    """N 準位の運動論を、Radau IIA で解く(初期条件と右辺は kinn.evolveN と同じ: 1 個の量子から、kinn.make_rhs)。
    返り値: y(届いた年齢まで)、t [s]、status(0 = 最後の年齢まで)、nfev、message。y0・t0_yr を渡せば、その状態から続ける。"""
    from types import SimpleNamespace
    from scipy.integrate import Radau
    f0 = kinn.make_rhs(sysN, M0, mu_eV, f_gev, gw=gw, inf_off=inf_off)
    N = sysN.nl
    ya = np.array([np.log(1.0 / sr.N0)] * N + [M0, chi0 * M0 ** 2]) if y0 is None else np.asarray(y0, float)
    te = np.clip(np.asarray(t_eval_yr, float) * sr.YR, 0.0, T_yr * sr.YR)
    atol = np.concatenate([np.full(N, 1e-6), [1e-12 * M0, 1e-12 * M0 ** 2]])
    nf = [0]

    def fcount(t, y):
        nf[0] += 1
        return f0(t, y)

    f, jac = kinn.radau_tools(fcount, N, FLOOR_DEPTH, FLOOR_S)      # 床つきの右辺と中心差分のヤコビアン(説明は kinn.radau_tools)

    k = int(np.searchsorted(te, t0_yr * sr.YR, side="right"))
    Y = np.full((N + 2, len(te)), np.nan)
    if k:
        Y[:, :k] = ya[:, None]                              # 始まりの時刻より前の年齢(始まりの状態のまま)
    msg = "ok"
    try:
        sol = Radau(f, t0_yr * sr.YR, ya, T_yr * sr.YR, rtol=rtol, atol=atol, jac=jac)
        while sol.status == "running" and nf[0] < max_nfev:
            m = sol.step()
            if sol.status == "failed":
                msg = "failed: " + str(m)
                break
            k1 = int(np.searchsorted(te, sol.t, side="right"))
            if k1 > k:
                Y[:, k:k1] = sol.dense_output()(te[k:k1])
                k = k1
        if k < len(te) and msg == "ok":
            msg = "cap" if nf[0] >= max_nfev else "stopped"
    except Exception as e:                                 # noqa: BLE001
        msg = "failed: " + repr(e)[:150]
    return SimpleNamespace(status=0 if k == len(te) else -1, y=Y[:, :k], t=te[:k], nfev=nf[0], message=msg)


def stability(sysN, M0, mu_eV, f_gev, t_s, Y, every=25, eps_min=1e-40):
    """解に沿って、右辺のヤコビアン(ln n・M・J について、占有率が eps_min より上の準位)の固有値を every 年齢ごとに出す。
    返り値: 調べた年齢の番号、振動する固有値(虚部が 0 でない)の実部の最大 x 年齢、実の固有値の最大 x 年齢。"""
    f = kinn.make_rhs(sysN, M0, mu_eV, f_gev)
    N = sysN.nl
    idxs = list(range(0, Y.shape[1], every))
    osc, real = np.zeros(len(idxs)), np.zeros(len(idxs))
    for q, i in enumerate(idxs):
        y0 = Y[:, i]
        act = [k for k in range(N) if np.exp(y0[k]) / y0[N] ** 2 > eps_min] + [N, N + 1]
        J = np.zeros((len(act), len(act)))
        for c, k in enumerate(act):
            h = 1e-6 if k < N else 1e-7 * max(abs(y0[k]), 1e-30)
            yp, ym = y0.copy(), y0.copy()
            yp[k] += h
            ym[k] -= h
            J[:, c] = ((f(0.0, yp) - f(0.0, ym)) / (2 * h))[act]
        ev = np.linalg.eigvals(J) * t_s[i]
        cplx = np.abs(ev.imag) > 1e-3 * np.abs(ev.real) + 1e-12
        osc[q] = ev.real[cplx].max() if cplx.any() else 0.0
        real[q] = ev.real[~cplx].max() if (~cplx).any() else 0.0
    return np.array(idxs), osc, real


RADAU_FINE = dict(rtol=1e-8, **kinn.AVG_FINE)             # 確かめの細かい設定(既定は rtol 1e-6 と kinn.evolveN_avg の既定)


def evolve_radau_checked(sysN, M0, chi0, mu_eV, f_gev, T_yr, t_eval_yr, tol=5e-3, dt_rel=5e-3, max_nfev=2000000, stab_every=25, plain=False):
    """kinn.evolveN_checked と同じ形の返り値を、Radau で作る(reftab8.solve_node が印 108・110 の節に使う)。
    kinn.evolveN_avg(solver="radau")を、既定の設定(rtol 1e-6)と細かい設定(rtol 1e-8 と kinn.AVG_FINE)で解き、chi の差が
    tol 以内(時刻のずれ dt_rel を許す。kinn._tol_dist)の、初めから続く年齢までを有効とする。跳びがなくても二つを比べる
    (Radau の既定の許容誤差は LSODA の既定より粗いので)。plain = True は平均を使わない Radau だけ(evolve_radau。切り分け用)。
    解に沿った固有値(stability)で、振動が育つ(実部 x 年齢 > OSC_GROW)最初の年齢を first_unstable に残す。CUT_UNSTABLE が
    True なら、そこから先を有効にしない。reason: "" / "cap" / "fail" / "disagree" / "unstable"。"""
    from types import SimpleNamespace
    if plain:
        a = evolve_radau(sysN, M0, chi0, mu_eV, f_gev, T_yr, t_eval_yr, rtol=RADAU_RTOL[0], max_nfev=max_nfev)
        b = evolve_radau(sysN, M0, chi0, mu_eV, f_gev, T_yr, t_eval_yr, rtol=RADAU_RTOL[1], max_nfev=max_nfev)
    else:
        a = kinn.evolveN_avg(sysN, M0, chi0, mu_eV, f_gev, T_yr, t_eval_yr, rtol=RADAU_RTOL[0], max_nfev=max_nfev, solver="radau")
        b = kinn.evolveN_avg(sysN, M0, chi0, mu_eV, f_gev, T_yr, t_eval_yr, max_nfev=max_nfev, solver="radau", **RADAU_FINE)
    na, nb = a.y.shape[1], b.y.shape[1]
    runs = [dict(status=x.status, njump=int(getattr(x, "njump", 0)), nrej=int(getattr(x, "nrej", 0)), nfev=int(x.nfev), nbh=int(getattr(x, "nbh", 0)), message=x.message) for x in (a, b)]
    n = min(na, nb)
    d = np.full(max(na, nb), np.nan)
    if n:
        d[:n] = kinn._tol_dist(a.t[:n], kinn.chi_of(a)[:n], kinn.chi_of(b)[:n], dt_rel)
    bad = np.flatnonzero(~(d[:n] <= tol))
    n_valid = int(bad[0]) if len(bad) else n
    nt = len(np.atleast_1d(t_eval_yr))
    reason = "disagree" if len(bad) else ("" if n_valid == nt else ("cap" if max(a.nfev, b.nfev) >= max_nfev else "fail"))
    y, t = (b.y, b.t) if nb >= na else (np.concatenate([b.y, a.y[:, nb:]], axis=1), a.t)
    avg = getattr(b, "avg", np.zeros(nb, int)) if nb >= na else np.concatenate([getattr(b, "avg", np.zeros(nb, int)), getattr(a, "avg", np.zeros(na, int))[nb:]])
    idx, osc, real = stability(sysN, M0, mu_eV, f_gev, t, y, every=stab_every) if y.shape[1] else (np.array([], int), np.array([]), np.array([]))
    un = np.flatnonzero(osc > OSC_GROW)
    first_un = int(idx[un[0]]) if len(un) else -1
    if CUT_UNSTABLE and len(un) and idx[un[0]] < n_valid:
        n_valid, reason = int(idx[un[0]]), "unstable"
    msg = "ok" if n_valid == nt else (f"valid to t = {t[n_valid - 1] / sr.YR:.3e} yr ({reason})" if n_valid else f"no valid age ({reason})")
    return SimpleNamespace(status=0 if n_valid == nt else -1, y=y, t=t, n_valid=n_valid, dchi=d, avg=avg, chi_amp=np.zeros(y.shape[1]),
                           reason=reason, runs=runs, message=msg, osc_max=float(osc.max()) if len(osc) else 0.0, real_max=float(real.max()) if len(real) else 0.0,
                           stab_idx=idx, stab_osc=osc, stab_real=real, first_unstable=first_un)


def run_point_radau(alpha, lf, M=10.0, chi0=0.9, kind=None, cap=3000000, T_yr=None):
    """一つの点を Radau で解いて保存する(out/work/e32/..._radau.npz。cmp で公開コードと比べられる)。"""
    import reftab8 as R
    kind = kind or kind_for(alpha)
    od = os.path.join(OUT, "work", "e32")
    os.makedirs(od, exist_ok=True)
    mu = alpha / (GNEW * M)
    sysN = system(kind)
    t0 = time.time()
    b = evolve_radau_checked(sysN, M, chi0, mu, 10.0 ** lf, T_yr or R.TAU_MAX / mu, R.TAU_GRID / mu, max_nfev=cap)
    secs = time.time() - t0
    chi = kinn.chi_of(b)
    tg = "a%g_f1e%g_M%g_c%g_%s_radau" % (alpha, lf, M, chi0, kind)
    np.savez(os.path.join(od, tg + ".npz"), t_yr=b.t / sr.YR, y=b.y, chi=chi, avg=b.avg, names=np.array([name(l) for l in sysN.levels]), mu=mu, dchi=b.dchi,
             stab_idx=b.stab_idx, stab_osc=b.stab_osc, stab_real=b.stab_real)
    info = dict(alpha=alpha, log10_f=lf, M=M, chi0=chi0, kind=kind, levels=len(sysN.levels), n_procs=len(sysN.procs), cap=cap, status=int(b.status), n_valid=int(b.n_valid),
                n_ages=int(b.y.shape[1]), reason=b.reason, runs=b.runs, t_last_yr=float(b.t[-1] / sr.YR) if b.y.shape[1] else None, t_valid_yr=float(b.t[b.n_valid - 1] / sr.YR) if b.n_valid else None,
                chi_last=float(chi[-1]) if len(chi) else None, max_dchi_two_settings=float(np.nanmax(b.dchi)) if len(b.dchi) else None, osc_max=b.osc_max, real_max=b.real_max, secs=secs)
    json.dump(info, open(os.path.join(od, tg + ".json"), "w"), indent=1)
    print(json.dumps(info), flush=True)
    return info


def kind_for(alpha):
    return "10t" if 0.119 <= alpha <= 0.203 else "8t"


# ---------- 超放射の率の大きさ ----------
def part_srcheck():
    """766・988 の超放射の率(解析式)で、宇宙年齢(1.4e10 yr)のうちに育てる e-fold の数の最大(1 Msun、スピンについての最大)。
    公開コードの表(766 だけ)があれば、解析式との比も。"""
    out = {}
    chis = np.linspace(0.0, 0.995, 200)
    for lv in TR:
        rows = []
        for a in (0.1, 0.2, 0.3, 0.4, 0.5, 0.52):
            g = np.array([sr.gamma_over_mu(a, c, *lv, sr.NORM_N) for c in chis])     # 占有数の率 / mu
            # mu = alpha / (G M)。1 Msun: G M / c^3 = 4.925490947e-6 s
            per_s = np.abs(g).max() * a / 4.925490947e-6
            rows.append(dict(alpha=a, max_abs_rate_over_mu=float(np.abs(g).max()), efolds_hubble_1Msun=float(per_s * 1.4e10 * 3.15576e7)))
        out[name(lv)] = rows
        print(name(lv), " ".join("a %.2f: %.1e" % (r["alpha"], r["efolds_hubble_1Msun"]) for r in rows), flush=True)
    fn = os.path.join(HERE, "..", "..", "Refs", "code", "wm_extract", "eigs", "Imag_ergC_pos_766.npz")
    if os.path.exists(fn):
        v = np.load(fn, allow_pickle=False)
        al, a, g = v[:, :, 0].ravel(), v[:, :, 1].ravel(), v[:, :, 2].ravel()
        ok = (g > 1e-90) & (a <= 0.995) & (al <= 0.52)
        r = np.array([x * sr.gamma_over_mu(float(x), float(s), 7, 6, 6) / y for x, s, y in zip(al[ok], a[ok], g[ok])])
        out["766_analytic_over_wm_table"] = dict(n=int(len(r)), median=float(np.median(r)), q05=float(np.quantile(r, 0.05)), q95=float(np.quantile(r, 0.95)))
        print("766 analytic / WM table:", out["766_analytic_over_wm_table"], flush=True)
    save_part("srcheck", out)


# ---------- 一つの点を解く ----------
GNEW = 7484169213.942707


def run_point(alpha, lf, cap=3000000, M=10.0, chi0=0.9, kind=None, tagx=""):
    import reftab8 as R
    kind = kind or kind_for(alpha)
    od = os.path.join(OUT, "work", "e32")
    os.makedirs(od, exist_ok=True)
    mu = alpha / (GNEW * M)
    sysN = system(kind)
    tr = []
    t0 = time.time()
    b = kinn.evolveN_avg(sysN, M, chi0, mu, 10.0 ** lf, R.TAU_MAX / mu, R.TAU_GRID / mu, max_nfev=cap, trace=tr)
    secs = time.time() - t0
    chi = kinn.chi_of(b)
    tg = "a%g_f1e%g_M%g_c%g_%s%s" % (alpha, lf, M, chi0, kind, tagx)
    np.savez(os.path.join(od, tg + ".npz"), t_yr=b.t / sr.YR, y=b.y, chi=chi, avg=b.avg, names=np.array([name(l) for l in sysN.levels]), mu=mu)
    info = dict(alpha=alpha, log10_f=lf, M=M, chi0=chi0, kind=kind, levels=len(sysN.levels), n_procs=len(sysN.procs), cap=cap, status=int(b.status), nfev=int(b.nfev), njump=int(b.njump),
                nrej=int(b.nrej), nbh=int(b.nbh), n_ages=int(b.y.shape[1]), t_last_yr=float(b.t[-1] / sr.YR) if b.y.shape[1] else None,
                chi_last=float(chi[-1]) if len(chi) else None, secs=secs)
    json.dump(info, open(os.path.join(od, tg + ".json"), "w"), indent=1)
    print(json.dumps(info), flush=True)
    return info


def cmp_point(alpha, lf, M=10.0, chi0=0.9, kind=None, tagx="", keep=("211", "322", "422", "433", "544", "766", "988"), wm="N5"):
    """run_point の解を、公開コードの解(E30 の Refs/code/wm_runs、27 準位)と並べる: スピンと、主な準位の占有率 eps = n / M^2。"""
    import glob
    kind = kind or kind_for(alpha)
    z = np.load(os.path.join(OUT, "work", "e32", "a%g_f1e%g_M%g_c%g_%s%s.npz" % (alpha, lf, M, chi0, kind, tagx)))
    t, y, chi, names = z["t_yr"], z["y"], z["chi"], [str(x) for x in z["names"]]
    N = len(names)
    d = os.path.join(HERE, "..", "..", "Refs", "code", "wm_runs", "M%g_c%g_a%g_f%.0e_%s" % (M, chi0, alpha, 10.0 ** lf, wm))
    g = lambda q: glob.glob(os.path.join(d, q))[0]
    tw, aw, md, sw = np.loadtxt(g("Time_*.dat")), np.loadtxt(g("Spin_*.dat")), np.loadtxt(g("Modes_*.dat")), np.loadtxt(g("States_*.dat"))
    wn = ["%d%d%d" % tuple(int(v) for v in r[:3]) for r in md]
    if sw.shape[0] != len(tw):
        sw = sw.T
    print("ours: %d ages to %.3e yr; public code to %.3e yr" % (len(t), t[-1] if len(t) else 0, tw[-1]))
    rows = []
    for T in [1e3, 1e4, 1e5, 1e6, 3e6, 1e7, 3e7, 1e8, 2e8, 5e8, 1e9, 3e9, 1.4e10]:
        if not len(t) or T > t[-1] * 1.001 or T > tw[-1] * 1.001:
            continue
        i, j = int(np.argmin(np.abs(t - T))), int(np.argmin(np.abs(tw - T)))
        eo = np.exp(y[:N, i]) / y[N, i] ** 2
        ew = np.exp(sw[j]) if sw[j].max() <= 0 else sw[j]
        rows.append(dict(T=T, chi_ours=float(np.interp(np.log(T), np.log(t), chi)), chi_wm=float(np.interp(np.log(T), np.log(tw[1:]), aw[1:]))))
        print("  T %.1e chi ours %.4f wm %.4f | log10 eps ours/wm: %s" % (T, rows[-1]["chi_ours"], rows[-1]["chi_wm"], " ".join(
            "%s %5.1f/%5.1f" % (k, np.log10(max(eo[names.index(k)], 1e-300)) if k in names else np.nan, np.log10(max(ew[wn.index(k)], 1e-300)) if k in wn else np.nan) for k in keep)))
    sel = (t >= 1e3) & (t <= tw[-1])
    if sel.any():
        dd = np.abs(chi[sel] - np.interp(np.log(t[sel]), np.log(tw[1:]), aw[1:]))
        print("  max |dchi| for 1e3 yr <= T <= %.2e yr: %.4f (at %.2e yr); median %.4f" % (t[sel][-1], dd.max(), t[sel][int(np.argmax(dd))], np.median(dd)))
        return dict(rows=rows, max_abs_dchi=float(dd.max()), at_yr=float(t[sel][int(np.argmax(dd))]), median_abs_dchi=float(np.median(dd)), common_end_yr=float(t[sel][-1]))
    return dict(rows=rows)


# ---------- 止まった節の見本 ----------
WMN = os.path.join(HERE, "..", "..", "Refs", "code", "wm_runs_nodes")
ENVJ = os.path.join(HERE, "..", "..", "Refs", "code", "wm_env")


def sample_stalled(n_each=(("p1band", 10), ("p1out", 4), ("p0", 6), ("m1", 16), ("m2", 4)), seed=32):
    """止まった節(reftab8.npz の status 1)から、区分ごとに無作為に選ぶ。p1band は 10 準位の帯(alpha 0.119--0.203)。"""
    import reftab8 as R
    d = R.stalled_nodes()
    groups = dict(p1band=d[110], p1out=[k for k in d[108] if k[0] == 1], p0=[k for k in d[108] if k[0] == 0],
                  m1=[k for k in d[108] if k[0] == -1], m2=[k for k in d[108] if k[0] == -2])
    rng = np.random.default_rng(seed)
    out = []
    for g, n in n_each:
        ks = groups[g]
        for i in sorted(rng.choice(len(ks), min(n, len(ks)), replace=False)):
            out.append((g, ks[i], 110 if g == "p1band" else 108))
    return out


def node_tag(key):
    return "p%d_a%d_s%d_f%d_m%d" % key


def wm_node(item, wall=240, nmax=5):
    """公開コード(nmax = 5 は既定の 27 準位、7 は 71 準位)で、表の節と同じ (M, chi0, alpha, f) を、表の使う範囲
    (mu T <= 0.13 eV yr)まで解く。結果は Refs/code/wm_runs_nodes(nmax = 7 は wm_runs_nodes7)。"""
    import subprocess
    import reftab8 as R
    g, key, lev = item
    a, sig, f, M, cs, chi0 = R.node_params(*key)
    mu = a / (GNEW * M)
    d = os.path.join(WMN + ("" if nmax == 5 else str(nmax)), node_tag(key))
    import glob
    if glob.glob(os.path.join(d, "Spin_*.dat")):
        return node_tag(key), "exists", 0.0
    os.makedirs(d, exist_ok=True)
    cmd = ["julia", "--project=" + ENVJ, os.path.join(HERE, "e30_wm_shim.jl"), "--MassBH", repr(float(M)), "--SpinBH", repr(float(chi0)), "--f_a", "%.6e" % f,
           "--alpha", repr(float(a)), "--Nmax", str(nmax), "--tau_max", "%.6e" % (0.13 / mu), "--n_times", "3000", "--t_save_start", "%.3e" % (1e-13 / mu),
           "--analytic_jac", "--outdir", os.path.abspath(d)]
    env = dict(os.environ, NL_MAX_WALL_SEC=str(wall))
    env.pop("WM_SRC_DIR", None)
    t0 = time.time()
    try:
        with open(os.path.join(d, "run.log"), "w") as fo:
            r = subprocess.run(cmd, stdout=fo, stderr=subprocess.STDOUT, timeout=wall * 4 + 300, env=env)
        st = "exit %d" % r.returncode
    except subprocess.TimeoutExpired:
        st = "timeout"
    json.dump(dict(group=g, key=list(key), levels=lev, alpha=a, sig=sig, f=f, M=M, chi0=chi0, mu=mu, cs=[float(x) for x in cs]), open(os.path.join(d, "node.json"), "w"))
    return node_tag(key), st, time.time() - t0


def part_wmnodes(nproc=2, nmax=5, wall=240, which="stalled"):
    from concurrent.futures import ThreadPoolExecutor
    items = sample_stalled() if which == "stalled" else [x for x in sample_solved() if x[2] >= 100]
    print(len(items), which, "nodes,", nproc, "at a time, N_max", nmax, flush=True)
    with ThreadPoolExecutor(nproc) as ex:
        for nm, st, sec in ex.map(lambda it: wm_node(it, wall=wall, nmax=nmax), items):
            print("%-24s %-8s %6.0f s" % (nm, st, sec), flush=True)


# ---------- 新しい系の確かめ ----------
def part_check():
    """(1) 保存則: 無限遠への過程と重力波を切ると、BH と雲の角運動量とエネルギーの和が保存するか(kinn.check_conservation と同じ)。
    (2) 補正の alpha -> 0 の切片: 格子の小さい alpha の 6 点に 2 次を当てはめて 0 へ延ばす(1 になるはず)。
    (3) 主な過程の補正と、公開コードの表(Refs/code/Axion_SR/src/rate_sve、スピン 0.95)の比。"""
    out = {}
    cons = []
    for kind in ("8t", "10t"):
        sysN = system(kind)
        N = sysN.nl
        for M, c0, al, f in [(10.0, 0.9, 0.15, 1e15), (10.0, 0.9, 0.25, 1e14), (10.0, 0.95, 0.40, 1e15)]:
            mu = al / (GNEW * M)
            Ts = np.logspace(0, 9, 40)
            # Radau で解く。kinn.evolveN(LSODA、BH の収支の確かめなし)は、無限遠への過程を切った減衰のない系で BH の J を
            # 右辺と無関係に動かすことがあり(E25 の解き手の誤りと同じ型)、系の確かめにならない(10 準位 + 766・988 で 37%)。
            b = evolve_radau(sysN, M, c0, mu, f, Ts[-1], Ts, rtol=1e-9, gw=False, inf_off=True, max_nfev=3000000)
            n = np.exp(b.y[:N])
            Mb, Jb = b.y[N], b.y[N + 1]
            a_sun = sr.alpha_of(1.0, mu)
            Jtot = Jb + np.array([lv[2] for lv in sysN.levels]) @ n
            w = np.array([[sr.omega_over_mu(a_sun * Mb[t], *lv, Jb[t] / Mb[t] ** 2) for t in range(len(Mb))] for lv in sysN.levels])
            Etot = Mb + a_sun * np.sum(w * n, axis=0)
            cons.append(dict(kind=kind, alpha=al, f=f, n_ages=int(b.y.shape[1]), message=b.message, nfev=int(b.nfev), dJ_rel=float(np.max(np.abs(Jtot / Jtot[0] - 1))), dE_rel=float(np.max(np.abs(Etot / Etot[0] - 1))),
                             chi_end=float(Jb[-1] / Mb[-1] ** 2), max_frac_766=float((n[sysN.levels.index((7, 6, 6))] / n.sum(axis=0)).max())))
            print("conservation", cons[-1], flush=True)
    out["conservation"] = cons
    z = np.load(os.path.join(OUT, "e32_corr_tr.npz"))
    A, C = z["alpha"], z["chi"]
    tot = z["C_inf"] + z["C_H"]
    ic = int(np.argmin(np.abs(C - 0.7)))
    inter = []
    for i, nm in enumerate(z["names"]):
        y = tot[:6, ic, i]
        if np.isfinite(y).all():
            inter.append(float(np.polyval(np.polyfit(A[:6], y, 2), 0.0)))
    inter = np.array(inter)
    out["intercept"] = dict(n=int(len(inter)), median=float(np.median(inter)), min=float(inter.min()), max=float(inter.max()),
                            share_within_0p05=float(np.mean(np.abs(inter - 1) < 0.05)))
    print("intercept", out["intercept"], flush=True)
    out["table"] = dict(done=int(z["done"].sum()), points=int(z["done"].size), error=int((z["note"] == 3).sum()), near_threshold=int((z["note"] == 2).sum()),
                        nan_values=int((~np.isfinite(tot[z["done"]])).sum()))
    # 公開コードの表との比(スピン 0.95。換算は e30_wm_code.part_si と同じ。kg は公開コードが 2026-11 から入れる規格化の見積もり)
    D = os.path.join(HERE, "..", "..", "Refs", "code", "Axion_SR", "src", "rate_sve")
    cmp_ = []
    P = load_procs()
    ctr, _ = load_corr()
    for i, p in enumerate(P):
        fn = os.path.join(D, "%s_%s_%s_%s_LvrHc_.dat" % (name(p["i"]), name(p["j"]), name(p["k"]), "Inf" if p["kind"] == "inf" else "BH"))
        if not os.path.exists(fn):
            continue
        d = np.loadtxt(fn, ndmin=2)
        d = d[d[:, 1] != 0.0]
        q = kinn.POW[p["kind"]]
        rows = []
        for al, g in d:
            if al < A[0] or al > A[-1]:
                continue
            ci, ch = ctr(float(al), 0.95)
            lead = p["kappa"] * al ** q * ((1 + np.sqrt(1 - 0.95 ** 2)) if p["kind"] != "inf" else 1.0)
            kg = float(np.prod([1 + 1.5 * al ** 2 / lv[0] ** 2 for lv in (p["i"], p["j"], p["k"])]))
            rows.append(dict(alpha=float(al), ours_C=float(ci[i] + ch[i]), ratio=float((ci[i] + ch[i]) * lead / g), ratio_with_kg_estimate=float((ci[i] + ch[i]) * lead / g * kg)))
        if rows:
            cmp_.append(dict(name=pname(p), kind=p["kind"], kappa=p["kappa"], rows=rows))
    for kd in ("BH", "BHres", "inf"):
        for lo, hi in ((0.05, 0.10), (0.10, 0.20), (0.20, 0.30), (0.30, 0.40), (0.40, 0.50)):
            x = np.array([r["ratio"] for c in cmp_ if c["kind"] == kd for r in c["rows"] if lo <= r["alpha"] < hi])
            if len(x):
                print("vs public tables %-5s alpha %.2f-%.2f: n %4d median %.3f  5%%-95%% %.3f-%.3f  min %.3f max %.3f  within 5%%: %.2f" % (
                    kd, lo, hi, len(x), np.median(x), np.quantile(x, 0.05), np.quantile(x, 0.95), x.min(), x.max(), np.mean(np.abs(x - 1) < 0.05)), flush=True)
                out.setdefault("vs_public_summary", []).append(dict(kind=kd, alpha_lo=lo, alpha_hi=hi, n=int(len(x)), median=float(np.median(x)), q05=float(np.quantile(x, 0.05)),
                                                                    q95=float(np.quantile(x, 0.95)), min=float(x.min()), max=float(x.max()), share_within_5pct=float(np.mean(np.abs(x - 1) < 0.05))))
    out["vs_public_tables"] = cmp_
    save_part("check", out)


# ---------- 節を新しい系で解く ----------
def _solve_item(args):
    """一つの節を、与えた系(levels の印)で本番と同じ解き方(evolveN_checked)で解き、表の年齢の格子の chi を返す。"""
    import reftab8 as R
    warnings.simplefilter("ignore")
    (g, key, lev), cap = args
    a, sig, f, M, cs, chi0 = R.node_params(*key)
    mu = a / sr.alpha_of(M, 1.0)
    t0 = time.time()
    try:
        b = R.evolve_checked(lev, M, chi0, mu, f, cap)
        nv = int(b.n_valid)
        N = b.y.shape[0] - 2
        top = np.argsort(-b.y[:N].max(axis=1))[:4] if b.y.shape[1] else []
        lv = R._system(lev).levels
        return dict(group=g, key=list(key), levels=int(lev), status=0 if nv == len(R.TAU_GRID) else 1, n_valid=nv, tau_valid=float(R.TAU_GRID[nv - 1]) if nv else 0.0,
                    reason=b.reason, runs=b.runs, secs=time.time() - t0, chi=[float(x) for x in kinn.chi_of(b)[:nv]], alpha=a, f=f, M=M, chi0=chi0, mu=mu,
                    osc_max=float(getattr(b, "osc_max", 0.0)), real_max=float(getattr(b, "real_max", 0.0)),
                    tau_unstable=float(R.TAU_GRID[b.first_unstable]) if getattr(b, "first_unstable", -1) >= 0 else None,
                    max_dchi_two=float(np.nanmax(b.dchi)) if len(b.dchi) and np.isfinite(b.dchi).any() else None,
                    top_levels=[(name(lv[i]), float(np.log10(np.exp(b.y[i].max()) / M ** 2))) for i in top])
    except Exception as e:                                 # noqa: BLE001
        return dict(group=g, key=list(key), levels=int(lev), status=2, n_valid=0, tau_valid=0.0, reason=repr(e)[:200], secs=time.time() - t0, chi=[], alpha=a, f=f, M=M, chi0=chi0, mu=mu)


def part_nodes(nproc=12, cap=4000000, which="stalled"):
    """止まった節の見本(sample_stalled)を、766・988 つきの系で解く。結果は out/work/e32/nodes_<which>.json。"""
    from multiprocessing import Pool
    import reftab8 as R
    items = sample_stalled() if which == "stalled" else (sample_solved() if which == "solved" else sample_solved(seed=34, per_piece=(70, 50, 50, 30), a_min=0.05, lf_max=20.5))
    if ARANGE is not None:                                 # 表が途中のとき: 補正の表がある alpha の節だけ
        items = [it for it in items if ARANGE[0] + 0.008 <= R.A_NODES[it[1][1]] <= ARANGE[1]]
    od = os.path.join(OUT, "work", "e32")
    os.makedirs(od, exist_ok=True)
    path = os.path.join(od, "nodes_%s_cap%g.json" % (which, cap))
    res = json.load(open(path)) if os.path.exists(path) else []
    done = {(tuple(r["key"]), r["levels"]) for r in res}
    jobs = [((g, key, lev), cap) for g, key, lev in items if (tuple(key), lev) not in done]
    jobs.sort(key=lambda j: -j[0][1][3])                   # f の大きい(自己相互作用の弱い、軽い)節から
    print(len(items), "items,", len(jobs), "to solve,", nproc, "workers, cap", cap, flush=True)
    with Pool(nproc) as pool:
        for r in pool.imap_unordered(_solve_item, jobs, chunksize=1):
            res.append(r)
            json.dump(res, open(path, "w"))
            print("%-8s %-22s lev %3d status %d tau_valid %.3g (%s) %5.0f s nfev %s" % (r["group"], tuple(r["key"]), r["levels"], r["status"], r["tau_valid"], r["reason"], r["secs"],
                                                                                   [x["nfev"] for x in r.get("runs", [])]), flush=True)


def sample_solved(seed=33, per_piece=(16, 12, 14, 6), a_min=0.13, lf_max=16.5):
    """止まっていない節(status 0)から、alpha >= a_min・log10 f <= lf_max の節を区分ごとに無作為に選ぶ。新しい系(印 + 100)で解いて、
    今の表の値(古い系の解)と比べる。"""
    import reftab8 as R
    z = np.load(os.path.join(OUT, "reftab8.npz"))
    rng = np.random.default_rng(seed)
    out = []
    for p, tg, m in zip(R.PIECES, ("p1", "p0", "m1", "m2"), per_piece):
        st, lv = z["status_" + tg], z["levels_" + tg]
        idx = np.argwhere((st == 0) & (R.A_NODES[:, None, None, None] >= a_min) & (R.LF_NODES[None, None, :, None] <= lf_max))
        for i in sorted(rng.choice(len(idx), min(m, len(idx)), replace=False)):
            ia, js, kf, il = (int(x) for x in idx[i])
            out.append(("ok" + tg, (int(p), ia, js, kf, il), int(lv[ia, js, kf, il]) + 100))
    return out


def _wm_summary(rows, k):
    x = np.array([r[k]["max_abs_dchi_time2pct"] for r in rows if k in r])
    full = int(sum(1 for r in rows if k in r and r[k].get("wm_tau_end", 0.0) >= 0.1299))
    if not len(x):
        return dict(n=0)
    return dict(n=int(len(x)), wm_reached_0p13=full, median=float(np.median(x)), max=float(x.max()), n_above_0p03=int((x > 0.03).sum()), n_above_0p01=int((x > 0.01).sum()))


def part_nodes_eval(cap=4000000):
    """見本の節の結果を、(a) 表の今の値(status・tau_valid)、(b) 公開コードの解(wmnodes)、(c) 古い系の解と比べる。"""
    import glob
    import reftab8 as R
    z = np.load(os.path.join(OUT, "reftab8.npz"))
    tgs = {1: "p1", 0: "p0", -1: "m1", -2: "m2"}
    od = os.path.join(OUT, "work", "e32")
    out = {}
    tab = R.load_table(os.path.join(OUT, "reftab8.npz"))
    fn = os.path.join(od, "nodes_stalled_cap%g.json" % cap)
    if os.path.exists(fn):
        rows = []
        for r in json.load(open(fn)):
            key = tuple(r["key"])
            tv_old = float(z["tau_valid_" + tgs[key[0]]][key[1:]])
            row = dict(group=r["group"], key=list(key), alpha=r["alpha"], log10_f=float(np.log10(r["f"])), M=r["M"], chi0=r["chi0"], status_new=r["status"], tau_valid_new=r["tau_valid"],
                       tau_valid_old=tv_old, reason=r["reason"], secs=r["secs"], nfev=[x["nfev"] for x in r.get("runs", [])], osc_max=r.get("osc_max"), max_dchi_two=r.get("max_dchi_two"),
                       tau_unstable=r.get("tau_unstable"),
                       top_levels=r.get("top_levels"))
            # 今の表の値(古い解き手と古い準位の組)と、古い解が有効だった年齢の半分までで比べる
            tau_all = R.TAU_GRID[:r["n_valid"]]
            so = (tau_all <= min(0.13, 0.5 * tv_old)) & (tau_all >= 1e-14)
            if so.sum() >= 2:
                co = R.lookup8(tab, tau_all[so] / r["mu"], np.full(so.sum(), r["alpha"]), np.full(so.sum(), r["chi0"]), np.full(so.sum(), r["f"]), np.full(so.sum(), r["M"]),
                               np.full(so.sum(), r["mu"]))[0]
                cn = np.array(r["chi"])[so]
                d2 = kinn._tol_dist(tau_all[so], cn, co, 0.02)
                row["old"] = dict(common_tau_end=float(tau_all[so][-1]), max_abs_dchi=float(np.abs(cn - co).max()), max_abs_dchi_time2pct=float(np.nanmax(d2)), chi_new_end=float(cn[-1]),
                                  chi_wm_end=float(co[-1]))
            for nmax in (5, 7):                            # 公開コードの解(N_max = 5 は既定、7 は 766 が普通の準位)
                d = os.path.join(WMN + ("" if nmax == 5 else str(nmax)), node_tag(key))
                fs = glob.glob(os.path.join(d, "Spin_*.dat"))
                if not (fs and r["n_valid"] > 1):
                    continue
                bn = os.path.basename(fs[0])[5:]
                tw = np.loadtxt(os.path.join(d, "Time_" + bn))
                aw = np.loadtxt(os.path.join(d, "Spin_" + bn))
                tau = R.TAU_GRID[:r["n_valid"]]
                T = tau / r["mu"]
                sel = (T <= tw[-1]) & (tau <= 0.13) & (T > 0)
                if sel.sum() < 2:
                    continue
                w = np.interp(np.log(T[sel]), np.log(tw[tw > 0]), aw[tw > 0], left=aw[0])
                dd = np.abs(np.array(r["chi"])[sel] - w)
                d2 = kinn._tol_dist(T[sel], np.array(r["chi"])[sel], w, 0.02)
                row["wm%d" % nmax] = dict(wm_tau_end=float(tw[-1] * r["mu"]), common_tau_end=float(tau[sel][-1]), max_abs_dchi=float(dd.max()), max_abs_dchi_time2pct=float(np.nanmax(d2)),
                                          median_abs_dchi=float(np.median(dd)), chi_new_end=float(np.array(r["chi"])[sel][-1]), chi_wm_end=float(w[-1]))
            rows.append(row)
            fm = lambda k: "-" if k not in row else "%.3f (2%%: %.3f) to tau %.2g [%.3f/%.3f]" % (row[k]["max_abs_dchi"], row[k]["max_abs_dchi_time2pct"], row[k]["common_tau_end"],
                                                                                           row[k]["chi_new_end"], row[k]["chi_wm_end"])
            print("%-7s %-20s a %.3f lf %5.2f M %3.0f | new st %d tau_valid %.3g (old %.2g) %-8s %4.0f s osc %.2g | old: %s | N5: %s | N7: %s" % (
                row["group"], key, row["alpha"], row["log10_f"], row["M"], row["status_new"], row["tau_valid_new"], tv_old, row["reason"], row["secs"], r.get("osc_max", 0.0), fm("old"), fm("wm5"),
                fm("wm7")), flush=True)
        n = len(rows)
        out["stalled"] = dict(n=n, solved_to_end=int(sum(r["status_new"] == 0 for r in rows)), reach_0p13=int(sum(r["tau_valid_new"] >= 0.13 for r in rows)),
                              old_reach_0p13=int(sum(r["tau_valid_old"] >= 0.13 for r in rows)), longer_than_old=int(sum(r["tau_valid_new"] > 1.01 * r["tau_valid_old"] for r in rows)),
                              shorter_than_old=int(sum(r["tau_valid_new"] < 0.99 * r["tau_valid_old"] for r in rows)), median_secs=float(np.median([r["secs"] for r in rows])),
                              total_secs=float(sum(r["secs"] for r in rows)), reasons={k: int(sum(r["reason"] == k for r in rows)) for k in sorted(set(r["reason"] for r in rows))},
                              vs_old=_wm_summary(rows, "old"), vs_wm5=_wm_summary(rows, "wm5"), vs_wm7=_wm_summary(rows, "wm7"), rows=rows)
        print({k: v for k, v in out["stalled"].items() if k != "rows"}, flush=True)
    for which in ("solved", "wide"):
        fn = os.path.join(od, "nodes_%s_cap%g.json" % (which, cap))
        if not os.path.exists(fn):
            continue
        rows = []
        for r in json.load(open(fn)):
            key = tuple(r["key"])
            tau = R.TAU_GRID[:r["n_valid"]]
            so = (tau <= 0.13) & (tau >= 1e-14)
            if so.sum() < 2:
                rows.append(dict(key=list(key), alpha=r["alpha"], log10_f=float(np.log10(r["f"])), M=r["M"], chi0=r["chi0"], status_new=r["status"], tau_valid_new=r["tau_valid"], reason=r["reason"],
                                 secs=r["secs"]))
                continue
            n = int(so.sum())
            co = R.lookup8(tab, tau[so] / r["mu"], np.full(n, r["alpha"]), np.full(n, r["chi0"]), np.full(n, r["f"]), np.full(n, r["M"]), np.full(n, r["mu"]))[0]
            cn = np.array(r["chi"])[so]
            d2 = kinn._tol_dist(tau[so], cn, co, 0.02)
            k = int(np.nanargmax(d2))
            rows.append(dict(key=list(key), group=r["group"], alpha=r["alpha"], log10_f=float(np.log10(r["f"])), M=r["M"], chi0=r["chi0"], status_new=r["status"], tau_valid_new=r["tau_valid"],
                             reason=r["reason"], secs=r["secs"], nfev=[x["nfev"] for x in r.get("runs", [])], tau_unstable=r.get("tau_unstable"), max_abs_dchi=float(np.abs(cn - co).max()),
                             max_abs_dchi_time2pct=float(np.nanmax(d2)), tau_at_max=float(tau[so][k]), chi_new_at_max=float(cn[k]), chi_old_at_max=float(co[k]), chi_new_end=float(cn[-1]),
                             chi_old_end=float(co[-1]), common_tau_end=float(tau[so][-1]), top_levels=r.get("top_levels")))
            x = rows[-1]
            print("%-5s %-20s a %.3f lf %5.2f M %3.0f chi0 %.3f | new st %d tau_valid %.3g %-8s %4.0f s | vs table: %.4f (2%%: %.4f) at tau %.1e [%.3f/%.3f] end [%.3f/%.3f] | top %s" % (
                x["group"], key, x["alpha"], x["log10_f"], x["M"], x["chi0"], x["status_new"], x["tau_valid_new"], x["reason"], x["secs"], x["max_abs_dchi"], x["max_abs_dchi_time2pct"], x["tau_at_max"],
                x["chi_new_at_max"], x["chi_old_at_max"], x["chi_new_end"], x["chi_old_end"], " ".join("%s %.1f" % tuple(t) for t in (x["top_levels"] or [])[:3])), flush=True)
        y = np.array([r["max_abs_dchi_time2pct"] for r in rows if "max_abs_dchi_time2pct" in r])
        out[which] = dict(n=len(rows), compared=int(len(y)), reach_0p13=int(sum(r["tau_valid_new"] >= 0.13 for r in rows)), median=float(np.median(y)) if len(y) else None,
                             max=float(y.max()) if len(y) else None, n_above_0p03=int((y > 0.03).sum()), n_above_0p01=int((y > 0.01).sum()), n_above_0p005=int((y > 0.005).sum()),
                             median_secs=float(np.median([r["secs"] for r in rows])), total_secs=float(sum(r["secs"] for r in rows)), rows=rows)
        print(which, {k: v for k, v in out[which].items() if k != "rows"}, flush=True)
    save_part("nodes_eval_cap%g" % cap, out)


def part_cost():
    """作り直しの費用の見積もり(この計算機の 1 コアの時間)。止まった節: 見本(sample_stalled、上限 1e6)の区分ごとの平均の時間 x
    その区分の止まった節の数。値が変わる範囲(alpha >= 0.2、log10 f >= 15)の止まっていない節: 広い見本(上限 3e5)の、その範囲の
    節の平均の時間 x 節の数。"""
    import reftab8 as R
    d = json.load(open(os.path.join(OUT, "e32.json")))
    rows = d["nodes_eval_cap1e+06"]["stalled"]["rows"]
    st = R.stalled_nodes()
    pop = dict(p1band=len(st[110]), p1out=sum(1 for k in st[108] if k[0] == 1), p0=sum(1 for k in st[108] if k[0] == 0), m1=sum(1 for k in st[108] if k[0] == -1),
               m2=sum(1 for k in st[108] if k[0] == -2))
    out = dict(stalled={})
    tot = 0.0
    for g, n in pop.items():
        sec = [r["secs"] for r in rows if r["group"] == g]
        ok = [r["tau_valid_new"] >= 0.13 for r in rows if r["group"] == g]
        out["stalled"][g] = dict(nodes=n, sample=len(sec), mean_secs=float(np.mean(sec)), core_hours=float(np.mean(sec) * n / 3600), share_reaching_0p13=float(np.mean(ok)))
        tot += np.mean(sec) * n
    out["stalled_nodes"] = int(sum(pop.values()))
    out["stalled_core_hours"] = float(tot / 3600)
    out["stalled_expected_reaching_0p13"] = float(sum(v["nodes"] * v["share_reaching_0p13"] for v in out["stalled"].values()))
    z = np.load(os.path.join(OUT, "reftab8.npz"))
    nreg, nreg_st, ntot = 0, 0, 0
    for p, tg in zip(R.PIECES, ("p1", "p0", "m1", "m2")):
        s_ = z["status_" + tg]
        reg = (R.A_NODES[:, None, None, None] >= 0.2) & (R.LF_NODES[None, None, :, None] >= 15.0) & (s_ >= 0)
        nreg += int(reg.sum())
        nreg_st += int((reg & (s_ == 1)).sum())
        ntot += int((s_ >= 0).sum())
    w = [r for r in d["nodes_eval_cap300000"]["wide"]["rows"] if r["alpha"] >= 0.2 and r["log10_f"] >= 15.0]
    msec = float(np.mean([r["secs"] for r in w]))
    out.update(all_nodes=ntot, region_nodes=nreg, region_stalled=nreg_st, region_not_stalled=nreg - nreg_st, region_sample=len(w), region_mean_secs=msec,
               region_core_hours=float(msec * (nreg - nreg_st) / 3600), union_nodes=int(sum(pop.values()) + nreg - nreg_st))
    out["total_core_hours"] = out["stalled_core_hours"] + out["region_core_hours"]
    save_part("cost", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    part = sys.argv[1]
    if part == "cost":
        part_cost()
        raise SystemExit
    if part == "cmp":
        cmp_point(float(sys.argv[2]), float(sys.argv[3]), kind=sys.argv[4] if len(sys.argv) > 4 else None, tagx=sys.argv[5] if len(sys.argv) > 5 else "",
                  wm=sys.argv[6] if len(sys.argv) > 6 else "N5")
        raise SystemExit
    if part == "radau":
        run_point_radau(float(sys.argv[2]), float(sys.argv[3]), kind=sys.argv[4] if len(sys.argv) > 4 else None)
        raise SystemExit
    if part == "check":
        part_check()
        raise SystemExit
    if part == "nodes":
        part_nodes(int(sys.argv[2]) if len(sys.argv) > 2 else 12, int(float(sys.argv[3])) if len(sys.argv) > 3 else 4000000, sys.argv[4] if len(sys.argv) > 4 else "stalled")
        raise SystemExit
    if part == "nodes_eval":
        part_nodes_eval(int(float(sys.argv[2])) if len(sys.argv) > 2 else 4000000)
        raise SystemExit
    if part == "wmnodes":
        part_wmnodes(int(sys.argv[2]) if len(sys.argv) > 2 else 2, int(sys.argv[3]) if len(sys.argv) > 3 else 5, int(sys.argv[4]) if len(sys.argv) > 4 else 240,
                     sys.argv[5] if len(sys.argv) > 5 else "stalled")
        raise SystemExit
    if part == "procs":
        part_procs(int(sys.argv[2]) if len(sys.argv) > 2 else 12)
    elif part == "corr":
        part_corr(int(sys.argv[2]) if len(sys.argv) > 2 else 12, limit=int(sys.argv[3]) if len(sys.argv) > 3 else None)
    elif part == "corrtest":
        _, ias, A, C = _grid()
        qs = [int(np.argmin(np.abs(A - float(x)))) for x in sys.argv[2].split(",")]
        ic = int(np.argmin(np.abs(C - 0.7)))
        part_corr(len(qs), only=[(q, ic) for q in qs])
    elif part == "srcheck":
        part_srcheck()
    elif part == "point":
        run_point(float(sys.argv[2]), float(sys.argv[3]), int(float(sys.argv[4])) if len(sys.argv) > 4 else 3000000, kind=sys.argv[5] if len(sys.argv) > 5 else None)
    else:
        raise SystemExit("part: procs | corr [nproc] [limit] | corrtest a1,a2 | srcheck | point alpha log10f [cap]")
