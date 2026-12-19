"""E85: 元の解き方で解けた節(境目の隣)を、手を入れた解き方で解いた結果(e85_truth.sh)と表の値の比べ。
実行(research/calc から): ~/miniforge3/bin/python3 e85_truth.py"""
import numpy as np
import e83_scaling as S
import e84_compare as C
import reftab8 as R
import wmtab


def main(d="out/work/wm_truth"):
    z = np.load(C.TAB)
    n = bad = 0
    for k in [tuple(int(x) for x in k) for k in np.load("out/work/e85_truth_nodes.npy")]:
        r = wmtab.read_run(d + "/" + wmtab.node_tag(k))
        if r is None or not r["success"]:
            print(k, "not finished"); continue
        a, sig, f, M, cs, chi0 = R.node_params(*k)
        lq = np.log10(r["t"] * a / (wmtab.GNEW * M))
        m = (S.LQ >= lq[0]) & (S.LQ <= lq[-1])
        e = np.abs(np.interp(S.LQ[m], lq, r["chi"]) - C.hist(C.tabrec(z, k), k)[m])
        n += 1; bad += e.max() > 0.005
        print(k, "max|dchi| %.5f" % e.max(), "" if e.max() <= 0.005 else "<-- other state")
    print("finished %d, different %d" % (n, bad))


if __name__ == "__main__" and len(__import__("sys").argv) > 1:
    main(__import__("sys").argv[1])
elif __name__ == "__main__":
    main()
