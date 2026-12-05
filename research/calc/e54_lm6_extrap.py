"""E54: l = m = 6 の列を n = 20 まで足す見当(16-6-6 ... 20-6-6 の 5 準位。ユーザー「n=20 まで足して試す」「外挿で見当」、2026-12-04)。

足す準位の自己相互作用の率の表は配られていない。公開コードの道具で作ると 1 過程に約 3.5 時間かかる(この節の試し)ので、ここでは
配られている表(n <= 15)の n による変わり方から外挿して作る。結果は見当である。
  rank     : E52 の解(範囲の内で列が育つ 6 点)で、列の各準位の d ln u/dt に効く過程を選ぶ(E53 の budget と同じ形。時刻は 500 点)。
             過程の「効き」= その過程の寄与 / max(得の合計, 損の合計) の、時刻と点についての最大
  validate : 外挿の確かめ。配られている表のうち、いちばん上の準位(15-6-6、または 14-6-6 と 15-6-6)を含む表を隠して、下の準位の表から当てる
  above15  : 外挿の確かめ(5 段まで)。公開コードには、n = 16 ... 45 の列の準位について、k33 x k33 -> n66 + BH と n66 x n66 -> k33 + 無限遠(k = 4 ... 9)の
             表だけが配られている(「45」の一覧)。n = 16 ... 20 のこの表を、n <= 15 の表からの外挿と比べる
  build    : n = 16 ... 20 の過程の一覧と率の表を作る -> Refs/code/wm_lm6b/src/rate_sve(git に入れない)
  lists    : 平らな時空の重力波の一覧(e52_gw_flat.jl で作った n <= 20 の一覧)から、124 準位(E52 の 119 + 5)の行を取り出す
  mksrc    : 入力一式(公開コードの写し Refs/code/wm_lm6b。E52 の wm_lm6 と同じ + 超放射の表 sr_tables_lm6b + 重力波の一覧 + build の結果)
  run [並列] [秒] [pid,...] : 解く(--Nmax 20。結果は wm_runs_pts/pid<番号>/N20lm6x)
  eval     : E52 の解(N15lm6)と比べる
  check20  : 実際に計算した n = 20 の 2 過程(この節の試し)と外挿を比べる
  balance  : 解の最後の時刻で、15-6-6・16-6-6・17-6-6 を増やす過程と減らす過程の大きさ(3 点)
  summary  : 記録からの数(道具の時間、解の時間、途中で止まった点、最初の版の結果)
最初の版(v0)の誤り: 公開コードの一覧は、入る 2 準位の順が決まっていない(15-6-6 866 433 と 10-6-6 15-6-6 866 の両方の形)。v0 は小さい順の形しか
  作らず、n66 x 866 -> 433 など 150 行が落ちて、16-6-6 が 9 点で育った。new_rows で両方の順を試すように直した。v0 の一覧は load_rate_input_n8p7lm6b_v0.txt、
  解は wm_runs_pts/pid<番号>/N20lm6x_v0、数は out/work/e54/e54_v0.json(どれも git に入れない。summary が数を e54.json に写す)。
外挿の決め方(1 つの「型」= 列の準位の場所を * に置きかえた過程。例: * 544 433 Inf):
  ln(係数) = a - 3 sum_i ln n_i + sum_i e_i / n_i^2 + d [n_1 = n_2]  を、alpha の点ごとに、列の準位が全部 n >= n_top - WIN の表に最小二乗で合わせる
  (n の大きい極限で、準位の波動関数の内側の部分は n^(-3/2) に比例するので、係数は列の準位 1 つにつき n^(-3)。その補正を 1/n^2 の 1 次まで)。
  合わせられない(表が足りない)・補正が大きすぎる(|e|/n_top^2 > 1)・残差の rms が 0.3 より大きい型は、なめらかでないとみなし、
  いちばん近い表(列の準位を 15 に置きかえた過程)に (n/15)^(-3) を掛ける(「決まった傾き」。出力では generic)。
足す過程: 配られている「45」の一覧の行(表が配られている。そのまま使う)と、列の準位を 15 に切りつめた過程(または、ちがう二つの新しい準位を 14 と 15 に置きかえた過程)が E52 の一覧にあるもの。
  無限遠か BH かは、公開コードの決め方(alpha = 0.1 のエネルギー)で確かめ、合わないものは入れない。
実行: research/calc から。出力: out/e54.json。公開コードの表・一覧の中身はリポジトリに写さない(数と比だけ)。
"""
import collections
import itertools
import json
import os
import re
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out")
WORK = os.path.join(OUT, "work", "e54")
import e41_kerr_resolve as E41  # noqa: E402
import e42_zero_fix as E42  # noqa: E402
import e48_n9_cost as E48  # noqa: E402
import e50_n9_gw_tables as E50  # noqa: E402
import e51_n9_resolve as E51  # noqa: E402
import e52_lm6_ladder as E52  # noqa: E402

CODE = E42.CODE
SRC = os.path.join(CODE, "wm_lm6b", "src")
SRTAB = os.path.join(CODE, "sr_tables_lm6b")
R0 = os.path.join(E52.SRC, "rate_sve")
NTOP, NNEW = 15, list(range(16, 21))
NEW = [(n, 6, 6) for n in NNEW]
NEWS = ["%d-6-6" % n for n in NNEW]
NR20 = os.path.join(WORK, "gw_nr_rates_Nmax_20.txt")
GWTAG = "20lm6"
GWLIST = os.path.join(WORK, "gw_nr_rates_Nmax_%s.txt" % GWTAG)
RIN = "load_rate_input_n8p7lm6b.txt"
KIND0, KIND = "N15lm6", "N20lm6x"
WIN, SLOPE, BLO, BHI, RMS = 5, -3.0, -6.0, 0.5, 0.3
IMP = os.path.join(WORK, "importance.json")
MODE = os.environ.get("E54_MODE", "inv2")      # "inv2": 下の式。"slope": 傾きも合わせる(比べる用)


def save_part(key, val):
    path = os.path.join(OUT, "e54.json")
    d = json.load(open(path)) if os.path.exists(path) else {}
    d[key] = val
    json.dump(d, open(path, "w"), indent=1, default=float)


def col(s):
    """列の準位なら n、ちがえば None"""
    if s in ("766", "866", "966"):
        return int(s[0])
    m = re.fullmatch(r"(\d+)-6-6", s)
    return int(m.group(1)) if m else None


def nm(n):
    return "%d66" % n if n < 10 else "%d-6-6" % n


def nlm(s):
    return tuple(int(x) for x in s.split("-")) if "-" in s else tuple(int(c) for c in s)


def erg(n, al=0.1):
    return 1.0 - al ** 2 / (2 * n ** 2) - al ** 4 / (8 * n ** 4)


def dest(r3):
    """公開コードの決め方(gen_custom_input.py と同じ規則)での行き先"""
    (n1, l1, m1), (n2, l2, m2), (n3, l3, m3) = (nlm(x) for x in r3)
    if erg(n1) + erg(n2) - erg(n3) > 1.0:
        return "Inf"
    if m1 + m2 == m3 and l1 + l2 == l3 and (l1 + l2 + l3) % 2 == 0:
        return "BH"
    return None


def rows0():
    return [tuple(ln.split()[:4]) for ln in open(os.path.join(R0, E52.RIN)) if len(ln.split()) >= 4]


def templates(rows):
    """型 -> {列の準位の n の組: 行}"""
    T = collections.defaultdict(dict)
    for r in rows:
        ns = [col(x) for x in r[:3]]
        if all(n is None for n in ns):
            continue
        key = tuple("*" if n is not None else x for n, x in zip(ns, r[:3])) + (r[3],)
        T[key][tuple(n for n in ns if n is not None)] = r
    return T


_tab = {}


def table(r):
    f = os.path.join(R0, "_".join(r) + "_LvrHc_.dat")
    if f not in _tab:
        _tab[f] = np.atleast_2d(np.loadtxt(f))
    return _tab[f]


def fill(key, ns):
    it = iter(ns)
    return tuple(nm(next(it)) if x == "*" else x for x in key[:3]) + (key[3],)


def image(pts, ns, top):
    """いちばん近い表: 切りつめ、なければ、ちがう二つの上の準位を top - 1 と top に"""
    c = tuple(min(n, top) for n in ns)
    if c in pts:
        return c
    hi = sorted({n for n in ns if n >= top})
    if len(hi) >= 2:
        mp = {hi[-1]: top, hi[-2]: top - 1}
        s = tuple(mp.get(n, min(n, top)) for n in ns)
        if s in pts:
            return s
    return None


def predict(key, pts, ns, top):
    """型 key の、列の準位 ns の表を、pts(n の組 -> 行。全部 n <= top)から外挿する。返り値: (表, 決め方) または (None, 理由)"""
    img = image(pts, ns, top)
    if img is None:
        return None, "no image"
    d0 = table(pts[img])
    al, y0 = d0[:, 0], d0[:, 1]
    star2 = key[0] == "*" and key[1] == "*"
    use = [p for p in pts if min(p) >= top - WIN and table(pts[p]).shape == d0.shape and np.allclose(table(pts[p])[:, 0], al, rtol=1e-6)
           and (table(pts[p])[:, 1] > 0).all()]
    generic = y0 * np.prod([(n / m) ** SLOPE for n, m in zip(ns, img)])
    if (y0 <= 0).any():
        return np.column_stack([al, generic]), "generic"
    k = len(ns)
    if len(use) == 0:
        return np.column_stack([al, generic]), "generic"
    feat = (lambda n: np.log(n)) if MODE == "slope" else (lambda n: 1.0 / n ** 2)
    off = (lambda p: 0.0) if MODE == "slope" else (lambda p: SLOPE * sum(np.log(n) for n in p))
    A = np.array([[1.0] + [feat(n) for n in p] + ([float(p[0] == p[1])] if star2 else []) for p in use])
    if len(use) < A.shape[1] + 1 or np.linalg.matrix_rank(A) < A.shape[1]:
        return np.column_stack([al, generic]), "generic"
    Y = np.log(np.array([table(pts[p])[:, 1] for p in use])) - np.array([off(p) for p in use])[:, None]   # (点, alpha)
    coef, *_ = np.linalg.lstsq(A, Y, rcond=None)
    res = np.sqrt(((A @ coef - Y) ** 2).mean(0))
    x = np.array([1.0] + [feat(n) for n in ns] + ([float(ns[0] == ns[1])] if star2 else []))
    fit = np.exp(x @ coef + off(ns))
    b = coef[1:1 + k]
    if MODE == "slope":
        ok = (b >= BLO).all(0) & (b <= BHI).all(0) & (res <= RMS)
    else:                                                                              # 補正が top で e 倍をこえない
        ok = (np.abs(b) / top ** 2 <= 1.0).all(0) & (res <= RMS)
    if ok.mean() < 0.5:                                                                # 型ごとに決める(alpha の点の半分より多くがなめらかなら、合わせを使う)
        return np.column_stack([al, generic]), "generic"
    return np.column_stack([al, np.where(ok, fit, generic)]), "fit"


def part_rank():
    import e35_wm_points as E35
    import e39_level_growth as G
    import e53_lm6_cause as E53
    L = rows0()
    COL = E53.COL
    pts = {p["pid"]: p for p in E35.points()}
    bylev = {k: [] for k in COL}
    for l4 in L:
        lv = [nlm(x) for x in l4[:3]]
        for k in COL:
            s = (lv[2] == k) - lv[:2].count(k)
            if s:
                bylev[k].append((l4, lv, s))
    imp = collections.defaultdict(float)
    for pid in E53.PIDS:
        r = G.read_run(E35.run_dir(pts[pid], KIND0))
        mi = {m: j for j, m in enumerate(r["modes"])}
        idx = np.unique(np.linspace(0, len(r["t"]) - 1, 500).astype(int))
        al = pts[pid]["alpha"] * np.asarray(r["M"])[idx] / r["M"][0]
        U = {m: np.asarray(r["u"][mi[m]])[idx] for m in mi}
        top = max(float(u.max()) for u in U.values())
        for k in COL:
            uk = U[k]
            if uk.max() < 1e-12 * top:
                continue
            sel = uk >= 1e-10 * uk.max()
            C = np.zeros((len(bylev[k]), len(idx)))
            for j, (l4, lv, s) in enumerate(bylev[k]):
                d = table(l4)
                d = d[(np.abs(d[:, 1]) > 0) & (np.abs(d[:, 1]) < 1e20)]
                if any(x not in U for x in lv) or len(d) < 2:
                    continue
                g = np.exp(np.interp(np.log(al), np.log(d[:, 0]), np.log(np.abs(d[:, 1]))))
                g[(al < d[0, 0]) | (al > d[-1, 0])] = 0
                C[j] = s * g * U[lv[0]] * U[lv[1]] * U[lv[2]] / uk
            den = np.maximum(np.where(C > 0, C, 0).sum(0), np.where(C < 0, -C, 0).sum(0))
            fr = (np.abs(C) / np.where(den > 0, den, np.inf))[:, sel].max(1)
            for (l4, lv, s), f in zip(bylev[k], fr):
                imp[(G.label(k),) + l4] = max(imp[(G.label(k),) + l4], float(f))
    rows = [dict(level=k[0], ch=list(k[1:]), imp=v) for k, v in imp.items() if v > 1e-6]
    json.dump(rows, open(IMP, "w"))
    per = {}
    for lev in sorted({o["level"] for o in rows}, key=lambda s: nlm(s)):
        x = sorted([o for o in rows if o["level"] == lev], key=lambda o: -o["imp"])
        per[lev] = dict(above_10pct=sum(o["imp"] > 0.1 for o in x), above_1pct=sum(o["imp"] > 0.01 for o in x), top=[(" ".join(o["ch"]), o["imp"]) for o in x[:12]],
                        all_lm_above_1pct=all(all(nlm(s)[1] == nlm(s)[2] for s in o["ch"][:3]) for o in x if o["imp"] > 0.01))
        print(lev, "1% 以上:", per[lev]["above_1pct"], "10% 以上:", per[lev]["above_10pct"], "| 1% 以上は全部 l = m:", per[lev]["all_lm_above_1pct"])
        for c, v in per[lev]["top"][:8]:
            print("    %.3f %s" % (v, c))
    chans = {tuple(o["ch"]) for o in rows if o["imp"] > 0.01}
    save_part("rank", dict(pids=list(E53.PIDS), per_level=per, channels_above_1pct=len(chans)))


def importance():
    d = collections.defaultdict(float)
    for o in json.load(open(IMP)):
        d[tuple(o["ch"])] = max(d[tuple(o["ch"])], o["imp"])
    return d


def part_validate():
    T = templates(rows0())
    imp = importance()
    out = {}
    for tag, hide in (("15 を隠す(1 段)", 15), ("14 と 15 を隠す(15 を当てる。2 段)", 14)):
        top = hide - 1
        st = collections.defaultdict(list)
        how = collections.Counter()
        worst = []
        for key, pts in T.items():
            low = {p: r for p, r in pts.items() if max(p) <= top}
            for p, r in pts.items():
                if max(p) != 15:
                    continue
                pr, h = predict(key, low, p, top)
                if pr is None:
                    how["当てられない(近い表がない)"] += 1
                    continue
                d = table(r)
                if d.shape != pr.shape or not np.allclose(d[:, 0], pr[:, 0], rtol=1e-6):
                    how["格子がちがう"] += 1
                    continue
                how[h] += 1
                m = (d[:, 0] >= 0.2) & (d[:, 0] <= 0.5) & (d[:, 1] > 0) & (pr[:, 1] > 0)
                if not m.any():
                    continue
                lr = np.log(pr[m, 1] / d[m, 1])
                cls = ["all", "all " + h]
                if imp.get(r, 0) > 0.01:
                    cls += ["imp>1%", "imp>1% " + h]
                    worst.append((float(np.abs(lr).max()), " ".join(r), h, imp[r]))
                if imp.get(r, 0) > 0.1:
                    cls.append("imp>10%")
                for c in cls:
                    st[c].append(lr)
        res = {}
        print(tag, dict(how))
        for c in sorted(st):
            x = np.concatenate(st[c])
            res[c] = dict(tables=len(st[c]), points=len(x), median_ratio=float(np.exp(np.median(x))), p16=float(np.exp(np.percentile(x, 16))), p84=float(np.exp(np.percentile(x, 84))),
                          abs_ln_median=float(np.median(np.abs(x))), abs_ln_p90=float(np.percentile(np.abs(x), 90)), abs_ln_max=float(np.abs(x).max()),
                          frac_within_20pct=float((np.abs(x) < np.log(1.2)).mean()), frac_above_2x=float((np.abs(x) > np.log(2)).mean()))
            print("   %-16s 表 %4d | 比の中央 %.3f(16–84%%: %.2f–%.2f)| 20%% 以内 %.2f | 2 倍より外 %.3f | 最大 %.1f 倍" % (
                c, len(st[c]), res[c]["median_ratio"], res[c]["p16"], res[c]["p84"], res[c]["frac_within_20pct"], res[c]["frac_above_2x"], np.exp(res[c]["abs_ln_max"])))
        worst.sort(reverse=True)
        for w in worst[:6]:
            print("      効く過程の外れ: %.2f 倍 %s(%s、効き %.2f)" % (np.exp(w[0]), w[1], w[2], w[3]))
        out["hide%d" % hide] = dict(how=dict(how), stats=res, worst_important=[dict(factor=float(np.exp(w[0])), ch=w[1], how=w[2], imp=w[3]) for w in worst[:10]])
    save_part("validate", out)


def new_rows():
    """足す過程と、その表。返り値: [(行, 表, 決め方)]、数えたもの"""
    T = templates(rows0())
    out, cnt, done = [], collections.Counter(), set()
    for key, pts in T.items():
        if not any(max(p) == NTOP for p in pts):
            continue
        k = len(next(iter(pts)))
        star2 = key[0] == "*" and key[1] == "*"
        for ns in itertools.product(range(7, NNEW[-1] + 1), repeat=k):
            if max(ns) <= NTOP:
                continue
            if image(pts, ns, NTOP) is None:
                continue
            r = fill(key, ns)
            u = (tuple(sorted(r[:2])) if star2 else r[:2]) + r[2:]                      # 一覧では、二つの入る準位の順が決まっていない(15-6-6 866 433 と 10-6-6 15-6-6 866 の両方の形がある)
            if u in done:                                                               # ので、両方の順を試し、同じ対は一度だけ入れる(v0 は大きい順を捨てていて、n 866 X などが落ちた)
                continue
            done.add(u)
            if dest(r[:3]) != r[3]:
                cnt["行き先が合わず、入れない"] += 1
                continue
            if shipped(r):                                                              # n > 15 の表が配られている過程は、それを使う
                out.append((r, None, "shipped"))
                cnt["shipped"] += 1
                continue
            pr, h = predict(key, pts, ns, NTOP)
            out.append((r, pr, h))
            cnt[h] += 1
    have = {r for r, _, _ in out}
    for r in rows45():                                                                  # 配られている「45」の一覧の行で、上の決め方に入らなかったもの
        if r not in have:
            out.append((r, None, "shipped"))
            cnt["shipped(45 の一覧だけ)"] += 1
    return out, cnt


def shipped(r):
    return os.path.exists(os.path.join(R0, "_".join(r) + "_LvrHc_.dat"))


def rows45():
    """配られている「45」の一覧のうち、足す準位を含み、ほかは E52 の 119 準位だけの行(表が配られているもの)"""
    old = E48.levels_of([r for r in rows0()])
    out = []
    for ln in open(os.path.join(E48.SVE0, "load_rate_input_Nmax_45.txt")):
        r = tuple(ln.split()[:4])
        if len(r) == 4 and any(x in NEWS for x in r[:3]) and all(x in old or x in NEWS for x in r[:3]) and shipped(r):
            out.append(r)
    return out


def part_above15():
    """5 段までの外挿の確かめ: n = 16 ... 20 の表が配られている過程で、外挿(n <= 15 の表だけから)と配られている表を比べる"""
    T = templates(rows0())
    res, per = collections.defaultdict(list), {}
    for r in rows45():
        ns = tuple(col(x) for x in r[:3] if col(x))
        key = tuple("*" if col(x) else x for x in r[:3]) + (r[3],)
        if key not in T:
            res["型が E52 の一覧にない"].append(None)
            continue
        pr, h = predict(key, T[key], ns, NTOP)
        d = np.atleast_2d(np.loadtxt(os.path.join(R0, "_".join(r) + "_LvrHc_.dat")))
        if pr is None or d.shape != pr.shape or not np.allclose(d[:, 0], pr[:, 0], rtol=1e-6):
            res["比べられない"].append(None)
            continue
        m = (d[:, 0] >= 0.2) & (d[:, 0] <= 0.5)
        lr = np.log(pr[m, 1] / d[m, 1])
        res[h].append(lr)
        per.setdefault(" ".join(key), {})[str(max(ns))] = dict(how=h, ratio_min=float(np.exp(lr.min())), ratio_max=float(np.exp(lr.max())))
    out = dict(counts={k: len(v) for k, v in res.items()}, per_template=per)
    for h in ("fit", "generic"):
        if res[h]:
            x = np.concatenate(res[h])
            out[h] = dict(tables=len(res[h]), median_ratio=float(np.exp(np.median(x))), ratio_min=float(np.exp(x.min())), ratio_max=float(np.exp(x.max())),
                          frac_within_20pct=float((np.abs(x) < np.log(1.2)).mean()), frac_above_2x=float((np.abs(x) > np.log(2)).mean()))
    print(json.dumps({k: v for k, v in out.items() if k != "per_template"}, indent=1, ensure_ascii=False))
    for k, v in per.items():
        print("%-22s" % k, " | ".join("%s: %.2f–%.2f(%s)" % (n, x["ratio_min"], x["ratio_max"], x["how"]) for n, x in sorted(v.items())))
    save_part("above15", out)


def part_build():
    rs = os.path.join(SRC, "rate_sve")
    if not os.path.isdir(SRC):
        shutil.copytree(E52.SRC, SRC, symlinks=True)
    rows, cnt = new_rows()
    imp = importance()
    seen = set()
    n_fam = collections.Counter()
    for r, pr, h in rows:
        assert r not in seen, r
        seen.add(r)
        if h.startswith("shipped"):
            assert os.path.exists(os.path.join(rs, "_".join(r) + "_LvrHc_.dat")), r
            continue
        assert not shipped(r), r                                                        # 配られている表を置き換えない
        np.savetxt(os.path.join(rs, "_".join(r) + "_LvrHc_.dat"), pr)
        img = tuple(nm(min(col(x), NTOP)) if col(x) else x for x in r[:3]) + (r[3],)
        if imp.get(img, 0) > 0.01:
            n_fam[h] += 1
    l0 = [ln for ln in open(os.path.join(R0, E52.RIN)) if len(ln.split()) >= 4]
    k0 = {tuple(ln.split()[:4]) for ln in l0}
    assert not (seen & k0)
    open(os.path.join(rs, RIN), "w").writelines(l0 + ["    ".join(r) + " \n" for r, _, _ in rows])
    per = collections.Counter(x for r, _, _ in rows for x in set(r[:3]) if x in NEWS)
    lev = E48.levels_of([ln.split()[:4] for ln in open(os.path.join(rs, RIN))])
    out = dict(rows_old=len(l0), rows_added=len(rows), rows=len(l0) + len(rows), levels=len(lev), how=dict(cnt), added_by_level=dict(per),
               added_all_lm=sum(all(nlm(s)[1] == nlm(s)[2] for s in r[:3]) for r, _, _ in rows), image_important_by_how=dict(n_fam),
               settings=dict(WIN=WIN, SLOPE=SLOPE, BLO=BLO, BHI=BHI, RMS=RMS))
    save_part("build", out)
    print(json.dumps(out, indent=1, ensure_ascii=False))


def part_lists():
    old = {s for _, a, b, _ in E50.rows(E52.GWLIST) for s in (a, b)}
    allowed = old | set(NEW)
    keep, pairs, n20 = [], {"ann": set(), "tr": set()}, 0
    for kind, a, b, ln in E50.rows(NR20):
        n20 += 1
        if a in allowed and b in allowed:
            keep.append(ln)
            if a in NEW or b in NEW:
                pairs[kind].add(frozenset((a, b)))
    with open(GWLIST, "w") as f:
        f.write("# GW NR rates: rows of the Nmax=20 list whose levels are in the Nmax=8 list, 911-977 or 10-6-6 ... 20-6-6\n")
        f.writelines(keep)
    k15 = {(k, a, b) for k, a, b, _ in E50.rows(E52.GWLIST)}
    k20 = {(k, a, b) for k, a, b, _ in E50.rows(GWLIST)}
    lm = lambda p: all(s[1] == s[2] for s in p)                                                        # noqa: E731
    out = dict(levels_old=len(old), levels=len(allowed), flat20_rows=n20, rows=len(keep), rows_old=len(k15), old_all_included=len(k15 - k20) == 0, added_rows=len(k20 - k15),
               tr_pairs=len(pairs["tr"]), ann_pairs=len(pairs["ann"]), ann_lm_pairs=sum(1 for p in pairs["ann"] if lm(p)))
    save_part("lists", out)
    print(json.dumps(out, indent=1))


def part_mksrc():
    rs = os.path.join(SRC, "rate_sve")
    if not os.path.isdir(SRC):
        shutil.copytree(E52.SRC, SRC, symlinks=True)
    sr = sorted(f for f in os.listdir(SRTAB) if f.startswith("Imag_"))
    for f in sr:
        assert not os.path.islink(os.path.join(rs, f)), f
        shutil.copy2(os.path.join(SRTAB, f), os.path.join(rs, f))
    shutil.copy2(GWLIST, os.path.join(rs, os.path.basename(GWLIST)))
    out = dict(sr_tables=len(sr), sr_levels=sorted({f.split("_")[-1].rsplit(".", 1)[0] for f in sr}),
               sr_meta={k: {x: v[x] for x in ("fail", "not_converged", "zero_rows", "alpha_nodes_ok_upto")} for k, v in json.load(open(os.path.join(SRTAB, "build_meta.json"))).items() if isinstance(v, dict)})
    save_part("mksrc", out)
    print(json.dumps(out, indent=1))


def part_run(nproc=3, wall=1500, only=None):
    assert os.path.exists(os.path.join(SRC, "rate_sve", RIN)), "run mksrc and build first"
    job0 = E41.job

    def job(pt):
        d, args = job0(pt)
        args[args.index("--Nmax") + 1] = "20"
        return d, args + ["--rate_input", os.path.join(SRC, "rate_sve", RIN), "--gw_table_nmax", GWTAG]

    E41.job, E41.KDIR, E42.KIND, E42.FIXSRC = job, E51.KDIR, KIND, SRC
    E42.part_run(nproc, wall, only)


def part_eval():
    import e35_wm_points as E35
    import e39_level_growth as G
    E42.KIND0, E42.KIND, E42.save_part = KIND0, KIND, save_part
    E42.part_eval()
    colv = [(n, 6, 6) for n in range(7, 21)]
    rows = []
    for pt in E35.points():
        a, b = G.read_run(E35.run_dir(pt, KIND0)), G.read_run(E35.run_dir(pt, KIND))
        if a is None or b is None:
            continue
        ua = {m: float(a["u"][i].max()) for i, m in enumerate(a["modes"])}
        ub = {m: float(b["u"][i].max()) for i, m in enumerate(b["modes"])}
        top = max(ub.values())
        act = bool(top > 1e-20)
        big = [m for m in ua if ua[m] >= 1e-3 * max(ua.values())]
        rows.append(dict(pid=pt["pid"], alpha=pt["alpha"], log10_f=float(np.log10(pt["f"])), top=top, active=act, t_end=float(b["t"][-1]),
                         lm6={G.label(k): ub[k] for k in colv}, lm6_before={G.label(k): ua[k] for k in colv if k in ua},
                         grown_new=[G.label(k) for k in NEW if act and ub[k] >= 1e-3 * top], grown_col=[G.label(k) for k in colv if act and ub[k] >= 1e-3 * top],
                         best_over_top=max(ub[k] for k in NEW) / top, max_abs_dln_umax_of_grown=float(max(abs(np.log(ub[m] / ua[m])) for m in big)), n_modes=len(b["modes"]),
                         channels=E41.kerr_channels(E35.run_dir(pt, KIND))))
    r = np.array([x["best_over_top"] for x in rows if x["active"]])
    out = dict(points=len(rows), active_points=int(sum(x["active"] for x in rows)), grown_new_points=[dict(pid=x["pid"], levels=x["grown_new"]) for x in rows if x["grown_new"]],
               best_over_top_max=float(r.max()), best_over_top_above={str(t): int((r >= t).sum()) for t in (1e-3, 1e-6, 1e-12)},
               dln_umax_grown_above_1=[dict(pid=x["pid"], dln=x["max_abs_dln_umax_of_grown"]) for x in rows if x["max_abs_dln_umax_of_grown"] > 1], rows=rows)
    save_part("levels", out)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
    for x in sorted([x for x in rows if x["active"]], key=lambda x: -x["best_over_top"])[:12]:
        print("pid %-9d a %.3f lf %5.2f | top %.1e | before: %s | now: %s | dln %.2f" % (x["pid"], x["alpha"], x["log10_f"], x["top"], " ".join("%s %.0e" % kv for kv in x["lm6_before"].items()),
                                                                                 " ".join("%s %.0e" % kv for kv in x["lm6"].items()), x["max_abs_dln_umax_of_grown"]))


def part_check20():
    """実際に計算した表(公開コードの道具、角度の積分は gl)と外挿の比。同じ道具で作った 15-6-6 の表と配られている表の比も"""
    sve = os.path.join(CODE, "Axion_SR", "src", "rate_sve")
    T = templates(rows0())
    out = {}
    for key in (("433", "433", "*", "BH"), ("*", "544", "433", "Inf")):
        row = {}
        for n in (15, 20):
            f = os.path.join(sve, "_".join(fill(key, (n,))) + "_e54test_.dat")
            if not os.path.exists(f):
                continue
            d = np.loadtxt(f)
            ref = table(T[key][(15,)]) if n == 15 else predict(key, T[key], (n,), NTOP)[0]
            row[str(n)] = dict(alpha=d[:, 0].tolist(), computed_over_table=(d[:, 1] / ref[:, 1]).tolist(), how="shipped" if n == 15 else predict(key, T[key], (n,), NTOP)[1])
            print(" ".join(key), "n =", n, "| 計算 / %s:" % ("配られている表" if n == 15 else "外挿"), " ".join("%.2f" % x for x in row[str(n)]["computed_over_table"]))
        out[" ".join(key)] = row
    save_part("check20", out)


def part_balance(pids=(1420, 64, 2618)):
    """解の最後の時刻で、15-6-6・16-6-6・17-6-6 を増やす過程と減らす過程の大きさ(率の係数 x 占有の積 / その準位の占有)。上から 5 つ"""
    import e35_wm_points as E35
    import e39_level_growth as G
    rs = os.path.join(SRC, "rate_sve")
    rows = [tuple(ln.split()[:4]) for ln in open(os.path.join(rs, RIN)) if len(ln.split()) >= 4]
    old = set(rows0())
    pts = {p["pid"]: p for p in E35.points()}
    out = {}
    for pid in pids:
        r = G.read_run(E35.run_dir(pts[pid], KIND))
        mi = {m: j for j, m in enumerate(r["modes"])}
        i = len(r["t"]) - 1
        al = pts[pid]["alpha"] * r["M"][i] / r["M"][0]
        res = {}
        for lev in ((15, 6, 6), (16, 6, 6), (17, 6, 6)):
            u = r["u"][mi[lev]]
            ch = []
            for l4 in rows:
                lv = [nlm(x) for x in l4[:3]]
                sg = (lv[2] == lev) - lv[:2].count(lev)
                if not sg or any(x not in mi for x in lv):
                    continue
                f = os.path.join(rs, "_".join(l4) + "_LvrHc_.dat")
                if not os.path.exists(f):
                    continue
                d = np.loadtxt(f)
                d = d[(np.abs(d[:, 1]) > 0) & (np.abs(d[:, 1]) < 1e20)]
                if len(d) < 2 or al < d[0, 0] or al > d[-1, 0]:
                    continue
                g = float(np.exp(np.interp(np.log(al), np.log(d[:, 0]), np.log(np.abs(d[:, 1])))))
                ch.append(dict(ch=" ".join(l4), coef=g, term=float(sg * g * np.prod([r["u"][mi[x]][i] for x in lv]) / u[i]), table="old" if l4 in old else "new"))
            ch.sort(key=lambda o: -abs(o["term"]))
            res[G.label(lev)] = dict(u_end=float(u[i]), u_max=float(np.max(u)), top=ch[:5])
        c15 = {o["ch"].replace("15-6-6", "N"): o["coef"] for o in res["15-6-6"]["top"]}
        for k, v in res.items():                                                        # 公開コードの表の値そのものは残さない。15-6-6 の同じ形の過程との比だけ
            for o in v["top"]:
                c = o.pop("coef")
                o["coef_over_15"] = c / c15[o["ch"].replace(k, "N")] if o["ch"].replace(k, "N") in c15 else None
        out[str(pid)] = dict(t_end=float(r["t"][i]), alpha=float(al), levels=res)
        print(pid, "alpha %.3f" % al)
        for k, v in res.items():
            print("  ", k, "u_max %.1e" % v["u_max"], " | ".join("%s %+.2e (x%s)" % (o["ch"], o["term"], o["coef_over_15"]) for o in v["top"][:3]))
    save_part("balance", out)


def part_summary():
    """記録からの数: 道具の時間、解の時間、途中で止まった点、最初の版(v0: 入る 2 準位の順の扱いの誤りで 150 行が落ちていた)の結果、足した n66 x 866 -> 433 の表"""
    import re as _re
    W = os.path.join(OUT, "work", "e54")
    d = json.load(open(os.path.join(OUT, "e54.json")))
    out = {}
    tt = {}
    for f in sorted(os.listdir(W)):
        if f.startswith("test_") and f.endswith(".log"):
            txt = open(os.path.join(W, f)).read()
            m, m2 = _re.search(r"([\d.]+) real", txt), _re.search(r"(\d+)  maximum resident", txt)
            if m:
                tt[f[5:-4]] = dict(real_s=float(m.group(1)), rss_gb=int(m2.group(1)) / 1e9)
    out["rate_tool"] = tt
    out["sr_build_wall_s"] = float(_re.search(r"wall (\d+) s", open(os.path.join(W, "sr_build.log")).read()).group(1))
    out["gw_flat"] = dict(zip(("states", "seconds", "lines"), [float(x) for x in _re.search(r"states=(\d+)\s+N=20 t=([\d.]+) s lines=(\d+)", open(os.path.join(W, "gw_flat.log")).read()).groups()]))
    rows = d["eval"]["rows"]
    for kind in (KIND0, KIND):
        sec = np.array([x[kind]["secs"] for x in rows])
        out["secs_" + kind] = dict(median=float(np.median(sec)), max=float(sec.max()), above_1000=int((sec > 1000).sum()), total_h=float(sec.sum() / 3600))
        out["stopped_" + kind] = [dict(pid=x["pid"], T_end=x[kind]["T_end"], secs=x[kind]["secs"]) for x in rows if x[kind]["T_end"] < 0.999 * 1.4e10]
    v0 = json.load(open(os.path.join(W, "e54_v0.json")))
    out["v0"] = dict(rows_added=v0["build"]["rows_added"], how=v0["build"]["how"], added_by_level=v0["build"]["added_by_level"], grown_new_points=v0["levels"]["grown_new_points"],
                     best_over_top_max=v0["levels"]["best_over_top_max"], rows_missing=d["build"]["rows_added"] - v0["build"]["rows_added"])
    rs = os.path.join(SRC, "rate_sve")
    a = np.loadtxt(os.path.join(rs, "15-6-6_866_433_Inf_LvrHc_.dat"))
    out["n66_866_433_over_15"] = {str(n): [float((np.loadtxt(os.path.join(rs, "%d-6-6_866_433_Inf_LvrHc_.dat" % n))[:, 1] / a[:, 1]).min()),
                                           float((np.loadtxt(os.path.join(rs, "%d-6-6_866_433_Inf_LvrHc_.dat" % n))[:, 1] / a[:, 1]).max())] for n in NNEW}
    L = d["levels"]["rows"]
    out["new_levels_umax"] = float(max(max(x["lm6"][nm(n)] for n in NNEW) for x in L))
    out["grown_levels_same_points"] = int(sum(1 for x in rows if set(x[KIND0]["grown"]) == set(x[KIND]["grown"])))
    out["dln_umax_of_grown_max"] = float(max(x["max_abs_dln_umax_of_grown"] for x in L if x["active"]))
    out["dln_umax_of_grown_top"] = sorted([(x["max_abs_dln_umax_of_grown"], x["pid"]) for x in L if x["active"]], reverse=True)[:4]
    out["spin_diff_top"] = sorted([(x[KIND0 + "_vs_" + KIND]["max_tol"], x["pid"]) for x in rows], reverse=True)[:4]
    save_part("summary", out)
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    a = sys.argv[2:]
    if sys.argv[1] == "run":
        part_run(int(a[0]) if a else 3, int(a[1]) if len(a) > 1 else 1500, [int(x) for x in a[2].split(",")] if len(a) > 2 else None)
    else:
        {"rank": part_rank, "validate": part_validate, "build": part_build, "lists": part_lists, "mksrc": part_mksrc, "eval": part_eval, "check20": part_check20, "above15": part_above15, "balance": part_balance, "summary": part_summary}[sys.argv[1]]()
