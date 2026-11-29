"""Check the merged table out/reftab8.npz (new, merged 2026-11-28; old = out/work/reftab8_v1_20261120.npz) against the result files it was built from, and against the old table.  Run from research/calc."""
import glob, json, os, sys, warnings
from collections import Counter
import numpy as np
sys.path.insert(0, os.getcwd())
warnings.simplefilter("ignore")
import reftab8 as R8
NEW, OLD = "out/reftab8.npz", "out/work/reftab8_v1_20261120.npz"
DIRS = ["out/work/h2_build8", "out/work/h2_cost8", "out/work/h2_buildm1", "out/work/h2_build10", "out/work/h2_resolve10"]
zn = {k: v for k, v in np.load(NEW).items()}
zo = {k: v for k, v in np.load(OLD).items()}
print("== 1. header")
for k in ("n_nodes", "n_missing", "n_failed", "n_extra", "caps"):
    print("  %s: new %s, old %s" % (k, zn[k], zo.get(k)))
prov = json.loads(str(zn["provenance"]))
print("  provenance: commit %s dirty %s numpy %s scipy %s" % (prov["commit"][:7], prov["dirty"], prov["numpy"], prov["scipy"]))
for s in json.loads(str(zn["sources"])):
    print("  source %-14s results %6d levels %s code %s" % (s["dir"], s["results"], s["levels"], [c[:90] for c in s["code"]]))
print("  grids equal to old:", all(np.array_equal(zn[k], zo[k]) for k in ("A_NODES", "LF_NODES", "M_NODES", "P8", "G_LT") + tuple(f"S_NODES_{t}" for t in R8.PIECE_TAG.values())))

print("== 2. every node equals the last result folder that has it (bit by bit)")
res, src, reason = {}, {}, {}
for d in DIRS:
    for f in R8._result_files([d]):
        z = R8._read_npz(f)
        L = z.get("levels_node", np.full(len(z["key"]), 8, np.int8))
        for i, k in enumerate(z["key"]):
            kk = tuple(int(x) for x in k)
            res[kk] = (z["LT"][i], z["RZ"][i], int(z["status"][i]), float(z["tau_valid"][i]), int(L[i]))
            src[kk] = os.path.basename(d); reason[kk] = str(z["reason"][i])
want = R8.all_nodes()
bad = 0
for k in want:
    tg = R8.PIECE_TAG[k[0]]; idx = k[1:]
    lt, rz, st, tv, lv = res[k]
    if not (np.array_equal(zn[f"LT_{tg}"][idx], lt, equal_nan=True) and np.array_equal(zn[f"RZ_{tg}"][idx], rz, equal_nan=True)
            and zn[f"status_{tg}"][idx] == st and zn[f"tau_valid_{tg}"][idx] == np.float32(tv) and zn[f"levels_{tg}"][idx] == lv):
        bad += 1
print("  nodes %d, mismatches %d; source of each node: %s" % (len(want), bad, dict(Counter(src[k] for k in want))))

print("== 3. status and levels per piece (new | old)")
for p in R8.PIECES:
    tg = R8.PIECE_TAG[p]
    sn, so = zn[f"status_{tg}"], zo[f"status_{tg}"]
    solved = sn >= 0
    print("  piece %2d: nodes %6d; status new %s | old %s; levels %s" % (p, solved.sum(), dict(sorted(Counter(sn[solved].tolist()).items())),
          dict(sorted(Counter(so[so >= 0].tolist()).items())), dict(sorted(Counter(zn[f"levels_{tg}"][solved].tolist()).items()))))

print("== 4. the 10-level band (pieces 1 and 0, alpha 0.119-0.203)")
tenkeys = [tuple(int(x) for x in k) for k in np.load("out/work/build10_send/build8_nodes.npy")]
a10 = sorted({round(float(R8.A_NODES[k[1]]), 3) for k in tenkeys})
print("  nodes in the 10-level list: %d; alpha nodes %s" % (len(tenkeys), a10))
st = Counter(); lv = Counter(); rs = Counter(); short = Counter(); vshort = 0
for k in tenkeys:
    tg = R8.PIECE_TAG[k[0]]; idx = k[1:]
    s_ = int(zn[f"status_{tg}"][idx]); st[s_] += 1; lv[int(zn[f"levels_{tg}"][idx])] += 1
    if s_ == 1: rs[reason[k]] += 1
    tn, to = float(zn[f"tau_valid_{tg}"][idx]), float(zo[f"tau_valid_{tg}"][idx])
    if tn < 0.5 * to:
        short[(k[0], round(float(R8.A_NODES[k[1]]), 3))] += 1
        vshort += tn < 1e-3 <= to
        assert s_ == 1, (k, s_)
print("  status %s, levels %s, reasons of status 1: %s" % (dict(st), dict(lv), dict(rs)))
print("  range shorter than half of the old 8-level range: %d (below tau 1e-3: %d): %s" % (sum(short.values()), vshort, dict(sorted(short.items(), reverse=True))))
# outside the band nothing should be 10 levels
n10 = sum(int((zn[f"levels_{R8.PIECE_TAG[p]}"] == 10).sum()) for p in R8.PIECES)
print("  nodes with 10 levels in the whole table: %d" % n10)

print("== 5. resolve10 vs build10 for the same node (the later folder wins): is the later range ever shorter?")
b10, r10 = {}, {}
for d, dd in (("out/work/h2_build10", b10), ("out/work/h2_resolve10", r10)):
    for f in R8._result_files([d]):
        z = R8._read_npz(f)
        for i, k in enumerate(z["key"]):
            dd[tuple(int(x) for x in k)] = (float(z["tau_valid"][i]), int(z["status"][i]), str(z["reason"][i]))
both = [k for k in r10 if k in b10]
sh = [k for k in both if r10[k][0] < b10[k][0]]
r = np.array([r10[k][0] / b10[k][0] for k in sh]) if sh else np.array([])
print("  in both: %d; resolve10 range shorter than build10: %d (ratio < 0.5: %d, < 0.1: %d); longer: %d; same: %d"
      % (len(both), len(sh), (r < 0.5).sum(), (r < 0.1).sum(), sum(r10[k][0] > b10[k][0] for k in both), sum(r10[k][0] == b10[k][0] for k in both)))
if sh:
    w = sorted(sh, key=lambda k: r10[k][0] / b10[k][0])[:6]
    for k in w:
        print("    %s alpha %.3f lf %.2f: build10 %.3g (%s) -> resolve10 %.3g (%s)" % (k, R8.A_NODES[k[1]], R8.LF_NODES[k[3]], b10[k][0], b10[k][2] or "full", r10[k][0], r10[k][2] or "full"))

print("== 6. what changed against the old table outside the rebuilt regions")
tot = 0
for p in R8.PIECES:
    tg = R8.PIECE_TAG[p]
    same = np.array([np.array_equal(zn[f"LT_{tg}"][k[1:]], zo[f"LT_{tg}"][k[1:]], equal_nan=True) for k in want if k[0] == p])
    ks = [k for k in want if k[0] == p]
    by = Counter(src[k] for k, s in zip(ks, same) if not s)
    bys = Counter(src[k] for k, s in zip(ks, same) if s)
    print("  piece %2d: LT differs from old at %d nodes %s; identical at %d %s" % (p, (~same).sum(), dict(by), same.sum(), dict(bys)))
