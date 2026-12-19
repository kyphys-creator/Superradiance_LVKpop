"""E85: f の細かい走査(e85_fscan.sh)の読み取り。最後のスピンと、落ち着き先で占められている準位を並べる。
実行(research/calc から): ~/miniforge3/bin/python3 e85_fscan.py [フォルダ]"""
import glob, os, sys
import numpy as np


def main(D="out/work/wm_fscan"):
    for d in sorted(glob.glob(D + "/*/lf*")):
        fs = glob.glob(d + "/Spin_*.dat")
        if not fs or not os.path.exists(d + "/done.txt"):
            continue
        g = lambda n: np.loadtxt(fs[0].replace("Spin_", n + "_"))
        t, c, S, m, M = g("Time"), g("Spin"), g("States"), g("Modes"), g("MassBH")
        done = "Success" in [ln for ln in open(d + "/run.log", errors="replace") if "retcode" in ln][-1]
        i = np.argmin(np.abs(c - 0.8))          # スピンが 0.8 を通るときの占有
        s = S[:, i]
        o = [j for j in np.argsort(-s)[:9] if s[j] > 1e-3 * s.max()]
        print("%-5s %s %-4s chi_end %.5f  max(M)/M0-1 %.1e | %s" % (d.split("/")[-2], d.split("/")[-1], "ok" if done else "cap", c[-1], M.max() / M[0] - 1,
              " ".join("-".join(str(int(v)) for v in m[j][:3]) for j in o) if done else "t=%.1e yr" % t[-1]))


if __name__ == "__main__":
    main(*sys.argv[1:])
