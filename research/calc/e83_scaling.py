"""E83: 低い f での縮尺則(同じ alpha・初期スピン・質量なら、スピンの履歴は f^2 x 時刻だけで決まる)の検算と、
それで節を埋める方法の照合。

表の節 (p, ia, js, kf, il) の履歴 chi(log10 tau) を、f が n 節(0.25 n dex)高い節の履歴を時刻で 0.5 n dex 遅らせたもの
と比べる。物差しは |Delta chi| の最大(tau <= 1.3)。約束の物差し(時刻のずれ 2% を許す)も出す。

実行(research/calc から): ~/miniforge3/bin/python3 e83_scaling.py check | short | pairs | direct
  check: 埋め方の照合(解き方・alpha の帯・n・与える側の f ごとの誤差)。out/e83_scaling_check.json と out/e83_scaling_rows.npy に保存。
  short: 縮尺則に反して手前で止まる節(届いた進みが、より低い f の節より 0.05 を越えて小さい)の数。
  pairs: check の保存から、区分 1 の組を「受ける側・与える側の解き方」で分けた誤差の表(研究ノート E83 の表)。
  direct: 3 つの節を公開コードで解き直した結果(e83_direct.sh が out/work/wm_scalchk に作る)と、表の値、縮尺則の予言の比べ。
"""
import json
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reftab8 as R  # noqa: E402

TAB = "out/work/reftab8_wm_20261211.npz"
MOD_DIRS = ("wmprod5_full", "wmprod6_full", "wmprod7_full")      # 手を入れた解き方で解いた節の一覧
K_LO, K_HI = 13, 22                # log10 f = 11.25 ... 13.5
LQ = np.arange(-14.0, np.log10(1.3) + 1e-9, 0.02)
TOL = np.log10(1.02)
TAGS = {1: "p1", 0: "p0", -1: "m1"}


def modified():
    out = set()
    for d in MOD_DIRS:
        out |= {tuple(int(x) for x in k) for k in np.load("out/work/%s/solved_keys.npy" % d)}
    return out


def b_of(LT, RZ, lq):
    """節の進み b(log10 tau)。包絡(LT の逆)から落ち込み RZ を引く。"""
    fin = np.isfinite(LT)
    fin[0] = False
    if not fin.any():
        return np.zeros_like(lq)
    env = np.interp(lq, LT[fin], R.P8[fin], left=0.0, right=R.P8[fin][-1])
    rz = np.interp(lq, R.G_LT, np.nan_to_num(RZ, nan=0.0))
    return env - rz


def chi_of(b, p, sig, cs):
    return R.chi_of_w(R.w_of_b(b, p, sig), cs)


def reached(LT):
    fin = np.isfinite(LT)
    return np.where(fin.any(-1), R.P8[(fin * np.arange(len(R.P8))).max(-1)], 0.0)


def short_nodes(z, mod):
    out = []
    for p, t in TAGS.items():
        st = z["status_" + t]
        bm = reached(z["LT_" + t])
        for ia in range(st.shape[0]):
            for j in range(st.shape[1]):
                for il in (0, 1):
                    best = -1.0
                    for k in range(K_LO, K_HI + 1):
                        if st[ia, j, k, il] != 0:
                            continue
                        if bm[ia, j, k, il] < best - 0.05:
                            a, sig, _, _, cs, _ = R.node_params(p, ia, j, k, il)
                            d = float(chi_of(bm[ia, j, k, il], p, sig, cs) - chi_of(best, p, sig, cs))
                            out.append(dict(key=(p, ia, j, k, il), mod=(p, ia, j, k, il) in mod,
                                            b=float(bm[ia, j, k, il]), b_lower_f=float(best), dchi=d))
                        best = max(best, bm[ia, j, k, il])
    return out


def check(z, mod, bad):
    rows = []
    for p, t in TAGS.items():
        LT, RZ, st = z["LT_" + t], z["RZ_" + t], z["status_" + t]
        for ia in range(st.shape[0]):
            cs = tuple(float(x) for x in R.crit(R.A_NODES[ia]))
            for j in range(st.shape[1]):
                sig = float(R.S_NODES[p][j])
                for il in (0, 1):
                    ks = [k for k in range(K_LO, K_HI + 1) if st[ia, j, k, il] == 0 and (p, ia, j, k, il) not in bad]
                    if len(ks) < 2:
                        continue
                    chi = {k: chi_of(b_of(LT[ia, j, k, il], RZ[ia, j, k, il], LQ), p, sig, cs) for k in ks}
                    for k in ks:
                        for n in (1, 2, 3, 4):
                            kd = k + n
                            if kd not in chi:
                                continue
                            sh = [chi_of(b_of(LT[ia, j, kd, il], RZ[ia, j, kd, il], LQ - 0.5 * n + s), p, sig, cs)
                                  for s in np.linspace(-TOL, TOL, 9)]
                            d0 = np.abs(sh[4] - chi[k])
                            dt = np.min(np.abs(np.array(sh) - chi[k]), axis=0)
                            rows.append((p, ia, j, k, il, n, int((p, ia, j, k, il) in mod), int((p, ia, j, kd, il) in mod),
                                         float(d0.max()), float(dt.max()), float(chi[k][0] - chi[k][-1])))
    return np.array(rows)


def summarize(rows):
    out = {}
    bands = {"alpha idx 0-30": (0, 30), "alpha idx 31-37": (31, 37), "alpha idx 38-46": (38, 46)}

    def stat(m):
        if not m.any():
            return None
        d0, dt = rows[m, 8], rows[m, 9]
        return dict(n=int(m.sum()), plain_max=float(d0.max()), plain_q99=float(np.quantile(d0, 0.99)),
                    tol_max=float(dt.max()), tol_q99=float(np.quantile(dt, 0.99)), tol_med=float(np.median(dt)),
                    tol_gt_0p005=int((dt > 0.005).sum()), tol_gt_0p02=int((dt > 0.02).sum()))

    for p in (1, 0, -1):
        for name, (a0, a1) in bands.items():
            for kind, sel in (("unmodified pair", (rows[:, 6] == 0) & (rows[:, 7] == 0)),
                              ("pair with a modified node", (rows[:, 6] + rows[:, 7]) > 0)):
                for n in (1, 2, 3, 4):
                    for dmax in (21, 22):
                        m = (rows[:, 0] == p) & (rows[:, 1] >= a0) & (rows[:, 1] <= a1) & sel & (rows[:, 5] == n) & \
                            (rows[:, 3] + n <= dmax)
                        s = stat(m)
                        if s:
                            out["piece %d | %s | %s | n=%d | donor log10 f <= %.2f" % (p, name, kind, n, R.LF_NODES[dmax])] = s
    return out


def pairs():
    r = np.load("out/e83_scaling_rows.npy")
    r = r[(r[:, 0] == 1) & (r[:, 3] + r[:, 5] <= 21)]          # 区分 1、与える側は log10 f <= 13.25
    for name, a0, a1 in (("alpha idx 0-30", 0, 30), ("alpha idx 31-37", 31, 37), ("alpha idx 38-46", 38, 46)):
        for tm, dm, lab in ((0, 0, "unmodified <- unmodified"), (0, 1, "unmodified <- modified"),
                            (1, 0, "modified <- unmodified"), (1, 1, "modified <- modified")):
            m = (r[:, 1] >= a0) & (r[:, 1] <= a1) & (r[:, 6] == tm) & (r[:, 7] == dm)
            if not m.any():
                continue
            d, d0 = r[m, 9], r[m, 8]
            print("%-16s %-26s n %5d  median %.5f  q99 %.4f  max %.4f (plain %.4f)  >0.005: %4d (%.1f%%)  >0.02: %d"
                  % (name, lab, m.sum(), np.median(d), np.quantile(d, 0.99), d.max(), d0.max(), (d > 0.005).sum(),
                     100 * (d > 0.005).mean(), (d > 0.02).sum()))


DIRECT = "out/work/wm_scalchk"
DIRECT_NODES = [(1, 36, 0, 20, 0), (1, 36, 4, 19, 0), (1, 33, 16, 20, 0)]


def direct(z, mod):
    import glob
    import re
    for k in DIRECT_NODES:
        p, ia, j, kf, il = k
        t = TAGS[p]
        a, sig, f, M, cs, chi0 = R.node_params(*k)
        end = lambda kk, sh: float(chi_of(b_of(z["LT_" + t][ia, j, kk, il], z["RZ_" + t][ia, j, kk, il], LQ[-1:] - sh), p, sig, cs)[0])
        print("node %s  alpha %.4f  log10 f %.2f  chi0 %.4f  crit(211) %.4f" % (k, a, np.log10(f), chi0, cs[0]))
        print("   table (%s solver): end spin %.4f" % ("modified" if k in mod else "unmodified", end(kf, 0.0)))
        for n in (1, 2):
            kk = (p, ia, j, kf + n, il)
            if z["status_" + t][ia, j, kf + n, il] == 0:
                print("   scaling from log10 f %.2f (%s solver): end spin %.4f"
                      % (R.LF_NODES[kf + n], "modified" if kk in mod else "unmodified", end(kf + n, 0.5 * n)))
        runs = {}
        for v in ("prod", "tight", "orig"):
            d = os.path.join(DIRECT, v, "p%d_a%d_s%d_f%d_m%d" % k)
            log = open(os.path.join(d, "run.log"), errors="replace").read()
            fin = re.search(r"Final:\s+t=([0-9.e+-]+)\s+spin=([0-9.]+)", log)
            done = os.path.exists(os.path.join(d, "done.txt")) and "INCOMPLETE" not in log
            if not (fin and done):
                pr = re.findall(r"progress: wall ([0-9.]+) h  t = ([0-9.e+-]+)", log)
                print("   %-5s: not finished%s" % (v, " (wall %s h, t = %.3g yr)" % (pr[-1][0], float(pr[-1][1])) if pr else ""))
                continue
            secs = float(open(os.path.join(d, "done.txt")).read().split()[1])
            runs[v] = (np.loadtxt(glob.glob(os.path.join(d, "Time_*.dat"))[0]), np.loadtxt(glob.glob(os.path.join(d, "Spin_*.dat"))[0]))
            print("   %-5s: end spin %.6f  (%.0f s)" % (v, float(fin.group(2)), secs))
        if "orig" in runs:
            tt = np.logspace(3, np.log10(runs["orig"][0][-1]), 4000)
            o = np.interp(tt, *runs["orig"])
            for v in ("prod", "tight"):
                if v in runs:
                    d = np.abs(np.interp(tt, *runs[v]) - o)
                    print("   max |dchi| over the history, %s vs orig: %.2e (at t = %.2e yr)" % (v, d.max(), tt[np.argmax(d)]))
        elif "prod" in runs and "tight" in runs:
            tt = np.logspace(3, np.log10(runs["tight"][0][-1]), 4000)
            d = np.abs(np.interp(tt, *runs["prod"]) - np.interp(tt, *runs["tight"]))
            print("   max |dchi| over the history, prod vs tight: %.2e" % d.max())


def main():
    warnings.simplefilter("ignore")
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    if mode == "pairs":
        return pairs()
    z = dict(np.load(sys.argv[2] if len(sys.argv) > 2 else TAB, allow_pickle=True))
    mod = modified()
    if mode == "direct":
        return direct(z, mod)
    short = short_nodes(z, mod)
    if mode == "short":
        d = np.array([s["dchi"] for s in short])
        print("short nodes: %d (modified %d, unmodified %d); dchi median %.4f, 90%% %.4f, max %.4f"
              % (len(short), sum(s["mod"] for s in short), sum(not s["mod"] for s in short), np.median(d),
                 np.quantile(d, 0.9), d.max()))
        return
    rows = check(z, mod, {s["key"] for s in short})
    np.save("out/e83_scaling_rows.npy", rows)
    out = summarize(rows)
    json.dump(out, open("out/e83_scaling_check.json", "w"), indent=1)
    for k, s in out.items():
        print("%-95s n %6d  plain max %.4f  tol max %.4f q99 %.4f med %.5f  >0.005: %d  >0.02: %d"
              % (k, s["n"], s["plain_max"], s["tol_max"], s["tol_q99"], s["tol_med"], s["tol_gt_0p005"], s["tol_gt_0p02"]))


if __name__ == "__main__":
    main()
