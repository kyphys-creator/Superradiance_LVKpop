"""Read the plain-equation series of stuck nodes: which levels move, how fast, is it periodic, how far the BH moves."""
import sys, os, warnings
import numpy as np
sys.path.insert(0, os.getcwd()); warnings.simplefilter("ignore")
import sr
for fn in sys.argv[1:]:
    z = np.load(fn); t, y, names, mu = z["t"], z["y"], [str(x) for x in z["names"]], float(z["mu"])
    N = len(names); t0 = float(z["t0"]); sc = mu / sr.YR
    chi = y[:, N + 1] / y[:, N] ** 2
    print("== %s alpha %.3f lf %.2f M %g: tau0 %.4g, %d steps, dt/t %.3g, chi %.5f -> %.5f (d chi %.2e)" % (os.path.basename(fn), z["alpha"], np.log10(z["f"]), z["M"], t0 * sc, len(t), (t[-1] - t0) / t0, chi[0], chi[-1], chi[-1] - chi[0]))
    lnmax = y[:, :N].max()
    for i in range(N):
        v = y[:, i]
        if v.max() < lnmax - 60:
            continue
        # turning points of ln n
        d = np.diff(v); sgn = np.sign(d); sgn[sgn == 0] = 1
        tp = np.flatnonzero(sgn[1:] != sgn[:-1]) + 1
        big = []                                             # keep turning points separated by more than 0.5 in ln n
        last = v[0]
        for k in tp:
            if abs(v[k] - last) > 0.5:
                big.append(k); last = v[k]
        per = np.diff(t[big][::2]) if len(big) > 3 else np.array([])
        print("   %-4s ln n: start %8.2f end %8.2f min %8.2f max %8.2f | swings > 0.5: %4d%s" % (
            names[i], v[0], v[-1], v.min(), v.max(), len(big),
            ("; period: median %.3g s = %.3g t (min %.3g max %.3g t); amplitude median %.1f e-folds" % (np.median(per), np.median(per) / t0, per.min() / t0, per.max() / t0, np.median(np.abs(np.diff(v[big])))) if len(per) else "")))
    # steps per unit time
    h = np.diff(t)
    print("   step size: median %.3g s = %.3g t; fastest rate in the right-hand side ~ 1/h" % (np.median(h), np.median(h) / t0))
