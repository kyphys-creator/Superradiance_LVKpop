"""Piece -1 version of hole_sample.py (2026-11-29): BHs born between the 322 and 433 critical spins.
Classify how the solver stops across the range where the merged table is not valid.
Stratified sample of nodes that stop early (piece -1, tau_valid < 0.075): solve each with the production averaging solver (default settings,
trace, cap calls), then from the last state integrate the plain equations for a bounded number of calls and measure:
swings of any level (sawtooth), step size, the perturbativity measure x = Gamma_k tau_X (BGLS A14), the largest
per-particle rate in units of mu and of the 322-211 level spacing.
usage (research/calc): holem1_sample.py <nproc> <cap> [plain calls] [first n nodes]      -> out/e25_holem1_sample.json"""
import json, os, pickle, sys, time, warnings
from types import SimpleNamespace
import numpy as np
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.simplefilter("ignore")
import kinn, kinn_dbg as KD, reftab8 as R8, sr, si
from scipy.integrate import LSODA
NPROC, CAP = int(sys.argv[1]), int(float(sys.argv[2])); PLAIN = int(float(sys.argv[3])) if len(sys.argv) > 3 else 200000
res = pickle.load(open("out/work/hole_res.pkl", "rb"))
A, LF = R8.A_NODES, R8.LF_NODES
rng = np.random.default_rng(1128)
def cell(a, lf):
    ia = int(np.argmin(np.abs(A - a))); kf = int(np.argmin(np.abs(LF - lf)))
    return [k for k, v in res.items() if k[0] == -1 and k[1] == ia and k[3] == kf and v["status"] == 1 and v["tv"] < 0.075]
pick = []
for a in (0.244, 0.319, 0.418, 0.5):
    for lf in (9.0, 11.0, 12.5, 13.5, 14.5, 15.5):
        ks = cell(a, lf)
        if ks: pick.append(ks[int(rng.integers(len(ks)))])
if len(sys.argv) > 4:
    pick = pick[:int(sys.argv[4])]

def work(key):
    p, ia, js, kf, il = key
    lev = res[key]["lev"]
    a, sig, f, M, cs, chi0 = R8.node_params(*key); mu = a / sr.alpha_of(M, 1.0); sc = mu / sr.YR
    S = R8._system(lev); N = S.nl; names = [kinn.name(l) for l in S.levels]
    tr = []; t0 = time.time()
    try:
        r = KD.evolveN_avg(S, M, chi0, mu, f, R8.TAU_MAX / mu, R8.TAU_GRID / mu, max_nfev=CAP, trace=tr)
    except Exception as e:
        return dict(key=key, error=repr(e)[:200])
    n = r.y.shape[1]
    ev = [e for e in tr if "y_end" in e]
    if ev and (n == 0 or ev[-1]["t"] >= r.t[n - 1] * 0.999 if hasattr(r, "t") and n else True):
        ts, ys = float(ev[-1]["t"]), np.array(ev[-1]["y_end"], float)
    else:
        ts, ys = float(R8.TAU_GRID[n - 1] / mu * sr.YR), r.y[:, n - 1].astype(float)
    out = dict(key=key, alpha=round(float(a), 3), lf=float(np.log10(f)), sigma=float(sig), M=float(M), chi0=float(chi0), levels=lev,
               prod_reason=res[key]["reason"], prod_tv=res[key]["tv"], prod_nfev=sum(res[key]["nfev"]), status=int(r.status), nfev=int(r.nfev), njump=int(r.njump), nbh=int(r.nbh),
               tau_reached=float(R8.TAU_GRID[n - 1]) if n else 0.0, tau_state=ts * sc, secs_avg=time.time() - t0,
               events={k: sum(e["event"] == k for e in tr) for k in ("stall", "jump", "reject", "back to normal", "bh check")})
    chi = ys[N + 1] / ys[N] ** 2
    crit = [float(np.ravel(c)[0]) for c in cs]
    out.update(chi=float(chi), crit=crit, lnn={names[i]: round(float(ys[i]), 1) for i in range(N) if ys[i] > ys[:N].max() - 60})
    if r.status == 0:
        out["cls"] = "solved"
        return out
    # perturbativity at the state
    aa = sr.alpha_of(1.0, mu) * ys[N]; ci, ch = S.coef(aa, min(chi, 0.9999)); s4 = (si.MPL_GEV / f) ** 4; e = np.exp(ys[:N]) / ys[N] ** 2; tau = S.tau(aa, min(chi, 0.9999))
    rate = aa * (ci + ch) * s4 * e[S.I] * e[S.J]; xs = np.where(np.isfinite(rate * tau), rate * tau, -np.inf)
    q = int(np.argmax(xs)); q2 = int(np.nanargmax(rate))
    dw = abs(sr.omega_over_mu(aa, 3, 2, 2, chi) - sr.omega_over_mu(aa, 2, 1, 1, chi))
    out.update(x=float(xs[q]), x_proc=S.names[q], rate_mu=float(rate[q2] / aa), rate_proc=S.names[q2], rate_over_spacing=float(rate[q2] / aa / dw))
    # plain equations from the state
    fr = kinn.make_rhs(S, M, mu, f, gw=True)
    sol = LSODA(fr, ts, ys, ts * 10.0, rtol=1e-8, atol=1e-12)
    T, Y = [ts], [ys.copy()]
    while sol.status == "running" and sol.nfev < PLAIN:
        sol.step(); T.append(sol.t); Y.append(sol.y.copy())
    T, Y = np.array(T), np.array(Y)
    sw = {}
    for i in range(N):
        v = Y[:, i]
        d = np.diff(v); sg = np.sign(d); sg[sg == 0] = 1
        tp = np.flatnonzero(sg[1:] != sg[:-1]) + 1
        big, last = [], v[0]
        for k in tp:
            if abs(v[k] - last) > 2.0: big.append(k); last = v[k]
        if len(big) >= 4:
            per = np.diff(T[big][::2])
            sw[names[i]] = dict(swings=len(big), amp=float(np.median(np.abs(np.diff(v[big])))), period_over_t=float(np.median(per) / ts), top=float(v.max()))
    out.update(plain=dict(status=sol.status, steps=len(T), calls=int(sol.nfev), dt_over_t=float((T[-1] - ts) / ts), step_over_t=float(np.median(np.diff(T)) / ts),
                          dchi=float(Y[-1, N + 1] / Y[-1, N] ** 2 - chi), swings=sw,
                          drift={names[i]: float((Y[-1, i] - Y[0, i]) / max((T[-1] - ts) / ts, 1e-300)) for i in range(N) if ys[i] > ys[:N].max() - 60}))
    if sw:
        lv = max(sw, key=lambda k: sw[k]["amp"])
        out["cls"] = "sawtooth:" + lv
    elif sol.status == "finished":
        out["cls"] = "plain passes"
    elif out["plain"]["step_over_t"] < 1e-5:
        out["cls"] = "small steps"
    else:
        out["cls"] = "other"
    out["secs"] = time.time() - t0
    return out

if __name__ == "__main__":
    import multiprocessing as mp
    print("sample", len(pick), flush=True)
    rows = []
    with mp.get_context("fork").Pool(NPROC) as pool:
        for r in pool.imap_unordered(work, pick, chunksize=1):
            rows.append(r)
            if "error" in r:
                print("ERROR", r, flush=True); continue
            print("%s a %.3f lf %5.2f M %3g L%d | prod %s tv %.2g | here tau %.2g nfev %.2g jumps %d | %s | x %.2g rate %.2g mu | %.0f s" % (
                r["key"], r["alpha"], r["lf"], r["M"], r["levels"], r["prod_reason"], r["prod_tv"], r["tau_state"], r["nfev"], r["njump"], r.get("cls"), r.get("x", float("nan")), r.get("rate_mu", float("nan")), r.get("secs", r["secs_avg"])), flush=True)
            json.dump(rows, open("out/e25_holem1_sample.json", "w"), indent=0)
    print("done", flush=True)
