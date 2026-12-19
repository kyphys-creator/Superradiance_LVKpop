"""E85: 節のあいだの補間の誤差の照合。表の節でない点を公開コード(元の解き方、切り替えなし)で直接解き、単体版の候補
(out/work/e85_cand)の印 0・1 の値と比べる。

  plan     点を選び、ジョブの一覧を out/work/wm_offnode/{A,B}/jobs_<i>.tsv に書く(乱数の種は固定)。
           A = 渡す範囲の全体(alpha 0.03〜0.5、M 1〜300、chi0 0.05〜0.99、log10 f 11.25〜20.5)から 200 点。
           B = 問題の一角(区分 1、alpha 0.10〜0.38、log10 f 11.25〜13.6)から 80 点。
           C = A と同じ範囲から別の種で 200 点(印 5 を早める規則を決めたあとの、独立な確かめ。規則は A・B を見て決めたため)。
           plan のあとに組の名前を書く(例: plan C)。どれも、候補が「印 1 でスピンが 0.02 以上下がる年齢がある」と言う点だけを選ぶ(何も起きない点は比べる意味がない)。
  compare  解けた点について、年齢の格子(tau = mu T を 1e-9〜0.13 eV yr の対数等間隔 300 点)で候補の値と比べる。
           物差しは約束と同じ: |ln(T'/T)| <= 0.02 の中で |chi_table(T) - chi_direct(T')| の最小。それと、ずらさない差。
実行(research/calc から): ~/miniforge3/bin/python3 e85_offnode.py plan | compare。解くのは e85_offnode.sh。
"""
import importlib.util
import json
import os
import sys

import numpy as np

import reftab8 as R8
import wmtab

CAND = "out/work/e85_cand"
OUT = "out/work/wm_offnode"
NPROC = 5
TAUS = np.logspace(-9, np.log10(0.13), 300)


def model():
    spec = importlib.util.spec_from_file_location("chi_sr8_cand", os.path.join(CAND, "chi_sr8.py")); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.ChiSR8(os.path.join(CAND, "chi_sr8_tables.npz"))


def curve(m, M, c0, a, f):
    mu = a / (wmtab.GNEW * M)
    c, r = m(np.full(len(TAUS), M), np.full(len(TAUS), c0), TAUS / mu, np.full(len(TAUS), mu), np.full(len(TAUS), f))
    return c, r


def args_of(M, c0, a, f, outdir):
    mu = a / (wmtab.GNEW * M)
    return ["--MassBH", repr(float(M)), "--SpinBH", repr(float(c0)), "--f_a", "%.6e" % f, "--alpha", repr(float(a)), "--Nmax", "9", "--gw_model", "rel",
            "--tau_max", "%.6e" % (R8.TAU_MAX / mu), "--n_times", "3000", "--t_save_start", "%.3e" % (1e-13 / mu), "--analytic_jac", "--outdir", os.path.abspath(outdir),
            "--rate_input", os.path.join(wmtab.SRC, "rate_sve", wmtab.RIN), "--gw_table_nmax", wmtab.GWTAG]


SETS = (("A", 851, 200, (0.03, 0.5, 11.25, 20.5)), ("B", 852, 80, (0.10, 0.38, 11.25, 13.6)), ("C", 853, 200, (0.03, 0.5, 11.25, 20.5)))


def plan(names):
    """names の組だけ点を選ぶ(候補が変わると選ばれる点も変わるので、解いた組は選び直さない)。"""
    m = model(); pts = {}
    for name, seed, want, box in (s for s in SETS if s[0] in names):
        rng = np.random.default_rng(seed); got = []; tried = 0
        while len(got) < want:
            tried += 1
            a = float(np.exp(rng.uniform(np.log(box[0]), np.log(box[1])))); M = float(np.exp(rng.uniform(0, np.log(300.0)))); f = float(10 ** rng.uniform(box[2], box[3]))
            c0 = float(rng.uniform(0.05, 0.99))
            if name == "B":
                c1 = float(R8.crit(np.array([a]))[0][0])
                if c1 >= 0.985: continue
                c0 = float(rng.uniform(c1 + 0.005, 0.99))
            c, r = curve(m, M, c0, a, f)
            if np.any((r == 1) & (c0 - c >= 0.02)) and (name != "B" or np.mean(r == 1) >= 0.5):
                got.append((M, c0, a, f))
        pts[name] = got; print(name, "picked", want, "of", tried, "tried")
        d = os.path.join(OUT, name); os.makedirs(d, exist_ok=True)
        np.save(os.path.join(d, "points.npy"), np.array(got))
        for i in range(NPROC):
            with open(os.path.join(d, "jobs_%d.tsv" % i), "w") as fh:
                for j in range(i, want, NPROC):
                    fh.write("\t".join(args_of(*got[j], os.path.join(d, "pt%03d" % j))) + "\n")


def compare():
    m = model(); rep = {}
    for name in ("A", "B", "C"):
        d = os.path.join(OUT, name)
        if not os.path.exists(os.path.join(d, "points.npy")): continue
        pts = np.load(os.path.join(d, "points.npy")); rows = []; nsolved = ncap = nmiss = 0
        for j, (M, c0, a, f) in enumerate(pts):
            r = wmtab.read_run(os.path.join(d, "pt%03d" % j))
            if r is None: nmiss += 1; continue
            if not r["success"]: ncap += 1; continue
            nsolved += 1
            mu = a / (wmtab.GNEW * M); c, reg = curve(m, M, c0, a, f); lt = np.log(r["t"] * mu)
            dirc = lambda x: np.interp(x, lt, r["chi"], left=c0)
            x = np.log(TAUS); plain = np.abs(c - dirc(x)); sh = np.min([np.abs(c - dirc(x + s)) for s in np.linspace(-0.02, 0.02, 9)], axis=0)
            ok = np.isin(reg, (0, 1)); f5 = reg == 5
            rows.append(dict(j=j, M=M, chi0=c0, alpha=a, log10f=float(np.log10(f)), n01=int(ok.sum()), n5=int(f5.sum()), n3=int((reg == 3).sum()),
                             err01=float(sh[ok].max()) if ok.any() else 0.0, plain01=float(plain[ok].max()) if ok.any() else 0.0, err5=float(sh[f5].max()) if f5.any() else 0.0,
                             drop=float(c0 - r["chi"][-1])))
        e = np.array([x["err01"] for x in rows]) if rows else np.zeros(0)
        rep[name] = dict(points=len(pts), solved=nsolved, capped=ncap, not_run=nmiss)
        if len(e):
            rep[name].update(ages01=int(sum(x["n01"] for x in rows)), max_err01=float(e.max()), q50=float(np.median(e)), q90=float(np.quantile(e, .9)), q99=float(np.quantile(e, .99)),
                             points_above_0p03=int((e > 0.03).sum()), points_above_0p01=int((e > 0.01).sum()), max_plain01=float(max(x["plain01"] for x in rows)),
                             ages5=int(sum(x["n5"] for x in rows)), max_err5=float(max(x["err5"] for x in rows)),
                             worst=sorted(rows, key=lambda x: -x["err01"])[:8])
        json.dump(rows, open(os.path.join(d, "rows.json"), "w"))
    json.dump(rep, open("out/e85_offnode.json", "w"), indent=1); print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    plan(sys.argv[2:]) if sys.argv[1] == "plan" else compare()
