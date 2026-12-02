"""E46: 消滅の Teukolsky の表の使えない行(E44)が、照合の 60 点の答えに効くかの確かめ。
使えない行は、公開コードが近くの使える行から埋める。その埋めた値を F 倍(F = 1, 10, 0.1)にした表で解き直し、答えが動くかを見る。
  mk            : 表のフォルダ Refs/code/gw_kerr_annF_<名>(git に入れない)を作る。遷移の表は gw_kerr_all へのリンク。消滅の表は、使えない行を
                  「同じスピンの列で ln(alpha) がいちばん近い使える行の比 × F」に書き替え、印を ok にする(使える行が 1 つもない表は、全部の行の比を F にする)。
                  F = 1 は、この埋め方が公開コードの埋め方と同じ答えを出すかの確かめ。
  run [並列] [秒] : 60 点を、3 通りの表で解く(設定は E45 と同じ。結果は wm_runs_pts/pid<番号>/N8kerr_annF_<名>)
  eval          : E45 の解(N8kerr_all)と比べる
実行: research/calc から。出力: out/e46.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out")
import e33_nmax8 as E33  # noqa: E402
import e35_wm_points as E35  # noqa: E402
import e40_kerr_tables as E40  # noqa: E402
import e41_kerr_resolve as E41  # noqa: E402
import e42_zero_fix as E42  # noqa: E402
import e45_gw_all_resolve as E45  # noqa: E402

FACT = {"x1": 1.0, "x10": 10.0, "x0p1": 0.1}
KDIR = lambda nm: os.path.join(E45.CODE, "gw_kerr_annF_" + nm)   # noqa: E731
KIND = lambda nm: "N8kerr_annF_" + nm                             # noqa: E731


def save_part(key, val):
    path = os.path.join(OUT, "e46.json")
    d = json.load(open(path)) if os.path.exists(path) else {}
    d[key] = val
    json.dump(d, open(path, "w"), indent=1, default=float)


def _use(c):
    st = c[13].split(":")[0]
    try:
        chk = float(c[14])
    except (ValueError, IndexError):
        chk = float("nan")
    r = float(c[4])
    return np.isfinite(r) and r > 0 and (st in ("ok", "broad") or (st == "noisy" and abs(chk) <= 0.05))   # 公開コードの gw_kerr_usable と同じ判定


def rewrite(src, dst, F):
    head, rows = [], []
    for ln in open(src):
        (head if ln.startswith("#") or not ln.strip() else rows).append(ln)
    C = [r.split() for r in rows]
    use = np.array([_use(c) for c in C])
    la, sp = np.array([np.log(float(c[0])) for c in C]), np.array([float(c[1]) for c in C])
    n_fill = 0
    for i, c in enumerate(C):
        if use[i]:
            continue
        n_fill += 1
        gnr = float(c[3])
        if use.any():
            d = np.abs(la - la[i]) + 100.0 * np.abs(sp - sp[i])      # 同じスピンの列を優先
            d[~use] = np.inf
            j = int(np.argmin(d))
            ratio = float(C[j][4]) * F
            h = float(C[j][10]) / float(C[j][2]) if float(C[j][2]) != 0 else float("nan")
            lfrac = C[j][15] if len(C[j]) > 15 else "-"
        else:
            ratio, h, lfrac = F, float("nan"), "-"
        gk = ratio * gnr
        c[2], c[4], c[10] = repr(gk), repr(ratio), repr(h * gk)
        c[13] = "ok"
        if len(c) > 14:
            c[14] = "0.0"
        if len(c) > 15:
            c[15] = lfrac
    open(dst, "w").write("".join(head) + "".join(" ".join(c) + "\n" for c in C))
    return len(C), n_fill, bool(use.any())


def part_mk():
    T = E40.tables(E45.KDIR)
    out = {}
    for nm, F in FACT.items():
        d = KDIR(nm)
        os.makedirs(d, exist_ok=True)
        n = dict(tr_links=0, ann=0, ann_rows=0, ann_filled=0, ann_no_usable=0)
        for k, p in T.items():
            q = os.path.join(d, os.path.basename(p))
            if os.path.lexists(q):
                os.remove(q)
            if k[0] == "tr":
                os.symlink(os.path.abspath(p), q); n["tr_links"] += 1
            else:
                r, f, any_use = rewrite(p, q, F)
                n["ann"] += 1; n["ann_rows"] += r; n["ann_filled"] += f; n["ann_no_usable"] += (not any_use)
        out[nm] = dict(factor=F, **n)
    save_part("mk", out)
    print(json.dumps(out, indent=1))


def part_run(nproc=6, wall=1500):
    for nm in FACT:
        E41.KDIR, E42.KIND = KDIR(nm), KIND(nm)
        E42.part_run(nproc, wall, None)


def part_eval():
    import kinn
    import e25_refs8 as E25
    TG = E25.TG
    inT = (TG >= 1e5) & (TG <= E35.T_END)
    base = "N8kerr_all"
    rows, summ = [], {}
    for pt in E35.points():
        row = dict(pid=pt["pid"], piece=pt["piece"], alpha=pt["alpha"], log10_f=float(np.log10(pt["f"])), in_region=bool(pt["alpha"] >= E35.R.REGION_A_MIN and pt["f"] >= 10.0 ** E35.R.REGION_LF_MIN))
        w0 = E33.read_wm(E35.run_dir(pt, base))
        g0 = E42._levels(E35.run_dir(pt, base))["grown"]
        for nm in FACT:
            d = E35.run_dir(pt, KIND(nm))
            w = E33.read_wm(d)
            if w is None:
                row[nm] = None; continue
            end = min(w0["t"][-1], w["t"][-1])
            n = int(np.searchsorted(TG, end * 1.0000001, side="right"))
            dd = kinn._tol_dist(TG[:n], E33.at(w0, TG)[:n], E33.at(w, TG)[:n], E42.DT_REL)
            g = E42._levels(d)["grown"]
            both = set(g) & set(g0)
            row[nm] = dict(T_end=float(w["t"][-1]), max_tol=float(dd[inT[:n]].max()), chi_end_diff=float(abs(w["chi"][-1] - w0["chi"][-1])), same_grown=set(g) == set(g0),
                           grown_diff=sorted(set(g) ^ set(g0)), max_height_ratio=float(max([abs(np.log(g[k] / g0[k])) for k in both] or [0.0])), ann_tabled=E41.kerr_channels(d)[0])
        rows.append(row)
    for nm in FACT:
        v = [r for r in rows if r[nm]]
        y = np.array([r[nm]["max_tol"] for r in v])
        top = sorted(v, key=lambda r: -r[nm]["max_tol"])[:5]
        summ[nm] = dict(solved=len(v), reached_end=int(sum(r[nm]["T_end"] >= E35.T_END * 0.999 for r in v)), within_1e_3=int((y <= 1e-3).sum()), within_0p03=int((y <= 0.03).sum()), max=float(y.max()),
                        same_grown=int(sum(r[nm]["same_grown"] for r in v)), max_ln_height_ratio=float(max(r[nm]["max_height_ratio"] for r in v)),
                        top=[dict(pid=r["pid"], alpha=r["alpha"], max_tol=r[nm]["max_tol"], grown_diff=r[nm]["grown_diff"]) for r in top])
    save_part("eval", dict(summary=summ, rows=rows))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    if part == "mk":
        part_mk()
    elif part == "run":
        part_run(int(sys.argv[2]) if len(sys.argv) > 2 else 6, int(sys.argv[3]) if len(sys.argv) > 3 else 1500)
    elif part == "eval":
        part_eval()
