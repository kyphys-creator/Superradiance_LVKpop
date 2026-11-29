"""Independent checks of the merged table in piece 1 (the reference curves refs8 do not cover piece 1).  Run from research/calc.
(A) the 840 nodes solved separately with 10 levels (chk10, solver before the BH-budget check): against the new and the old table at the same nodes
(B) the 53 direct kinetic solutions of E27 (off-node points, 8 or 10 levels, today's solver, cap 4e6): against lookup8 of the new and the old table.
    Measure: at each solved age t, min over t' within 2% of t of |table(t') - direct(t)| (the table is cheap, the direct grid is coarse)."""
import json, os, sys, warnings
from collections import Counter
import numpy as np
sys.path.insert(0, os.getcwd())
warnings.simplefilter("ignore")
import reftab8 as R8
import e24_outside as E24
import sr
NEW, OLD = "out/reftab8.npz", "out/work/reftab8_v1_20261120.npz"
E24.save_part = lambda key, val: None                       # do not touch out/e24.json
print("== (A) chk10 nodes (10 levels, solved separately) against the table at the same nodes")
import io, contextlib
out = {}
for nm, path in (("new", NEW), ("old", OLD)):
    with contextlib.redirect_stdout(io.StringIO()):
        rows = E24.part_chk10eval(["out/work/h2_chk10"], tabpath=path)
    out[nm] = rows
    d = np.array([r.get("max_dchi", np.nan) for r in rows])
    band = np.array([r["key"][0] in (1, 0) and 0.119 <= r["alpha"] <= 0.2035 for r in rows])
    ok = np.isfinite(d)
    print("  %s table: nodes %d, compared %d; |dchi| > 0.03: %d (in the 10-level band %d, outside %d); > 0.01: %d; max %.3f" % (
        nm, len(rows), ok.sum(), (d[ok] > 0.03).sum(), (d[ok & band] > 0.03).sum(), (d[ok & ~band] > 0.03).sum(), (d[ok] > 0.01).sum(), np.nanmax(d)))
    print("     in the band: compared %d, median %.2g, p99 %.2g, max %.3g" % ((ok & band).sum(), np.median(d[ok & band]), np.quantile(d[ok & band], 0.99), d[ok & band].max()))
w = sorted(out["new"], key=lambda r: -r.get("max_dchi", 0))[:8]
for r in w:
    print("     worst (new): key %s alpha %.3f sigma %.2f lf %.1f M %g: dchi %.3f at tau %.2g (table %.3f, chk10 %.3f), compared to tau %.2g, table status %d, chk10 %s" % (
        r["key"], r["alpha"], r["sigma"], r["lf"], r["M"], r.get("max_dchi", float("nan")), r.get("tau_at_max", float("nan")), r.get("chi8_at_max", float("nan")), r.get("chi10_at_max", float("nan")), r["tau_compared_to"], r["status8"], r["reason10"] or "full"))

print("== (B) E27 direct solutions against lookup8")
tabs = {"new": R8.load_table(NEW), "old": R8.load_table(OLD)}
W = np.exp(np.linspace(-np.log(1.02), np.log(1.02), 21))
rows = []
for fn in ("out/e27_direct.json", "out/e27_direct_half.json"):
    d = json.load(open(fn)); mu = d["mu_eV"]
    for r in d["points"]:
        nv = r["n_valid"]
        if nv == 0:
            continue
        t = np.array(r["ages_yr"])[:nv]; ref = np.array(r["chi"])
        a = float(sr.alpha_of(r["M"], mu))
        row = dict(mu=mu, gen=r["gen"], M=r["M"], chi0=r["chi0"], lf=r["log10_f"], alpha=a, levels=r["levels"], nv=nv)
        for nm, tab in tabs.items():
            T = (t[:, None] * W[None, :]).ravel(); n = len(T)
            c, valid, pc, spread, blk = R8.lookup8(tab, T, np.full(n, a), np.full(n, r["chi0"]), np.full(n, 10.0 ** r["log10_f"]), np.full(n, r["M"]), np.full(n, mu))
            c = c.reshape(nv, -1); valid = valid.reshape(nv, -1)
            e = np.abs(c - ref[:, None]).min(axis=1)
            v = valid[:, 10]                                    # validity at the age itself
            row[nm] = dict(max_all=float(e.max()), max_valid=float(e[v].max()) if v.any() else None, n_valid_table=int(v.sum()), piece=int(pc[0]),
                           t_at_max=float(t[int(np.argmax(np.where(v, e, -1)))]) if v.any() else None)
        rows.append(row)
for nm in ("new", "old"):
    mv = np.array([r[nm]["max_valid"] if r[nm]["max_valid"] is not None else np.nan for r in rows])
    cov = sum(r[nm]["n_valid_table"] for r in rows) / sum(r["nv"] for r in rows)
    print("  %s table: points %d; ages where the table is valid %.1f%%; max error over valid ages: median %.3g, max %.3g; points > 0.03: %d; > 0.01: %d" % (
        nm, len(rows), 100 * cov, np.nanmedian(mv), np.nanmax(mv), np.nansum(mv > 0.03), np.nansum(mv > 0.01)))
print("  per point (error over the ages where the table is valid; ages valid/solved): new | old")
for r in sorted(rows, key=lambda r: (r["mu"], r["gen"], r["M"], r["chi0"], r["lf"])):
    n, o = r["new"], r["old"]
    f = lambda x: "  -  " if x is None else "%.3f" % x
    print("   mu %.2fe-12 %s M %4.1f chi0 %.2f lf %.1f alpha %.3f L%d piece %d: %s (%d/%d) | %s (%d/%d)%s" % (
        r["mu"] / 1e-12, r["gen"], r["M"], r["chi0"], r["lf"], r["alpha"], r["levels"], n["piece"], f(n["max_valid"]), n["n_valid_table"], r["nv"], f(o["max_valid"]), o["n_valid_table"], r["nv"],
        "   <-- " if (n["max_valid"] or 0) > 0.03 or n["n_valid_table"] < o["n_valid_table"] else ""))
json.dump(rows, open("out/e25_merge_check_piece1.json", "w"), indent=1)
