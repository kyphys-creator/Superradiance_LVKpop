#!/bin/zsh
# E85: do the two branches at large alpha depend on the solver tolerance? Unmodified integration (no jumps, no
# quasi-steady steps), relative tolerance x1, x0.1, x0.01, three neighbouring nodes in f.
cd /Users/koichiromacstudio/Documents/Claude/Superradiance_LVKpop/research/calc
C=$PWD/../../Refs/code; D=$PWD/out/work/wm_branch
~/miniforge3/bin/python3 - <<'PY'
import os, wmtab
D = os.path.join("out", "work", "wm_branch")
for v in ("tol1", "tol0.1", "tol0.01"):
    for k in [(1, 42, 15, 18, 0), (1, 42, 15, 19, 0), (1, 42, 15, 20, 0)]:
        d = os.path.abspath(os.path.join(D, v)); os.makedirs(d, exist_ok=True)
        open(os.path.join(d, "jobs_%s.tsv" % wmtab.node_tag(k)), "w").write("\t".join(wmtab.node_args(k, os.path.join(d, wmtab.node_tag(k)))) + "\n")
PY
for v in tol1 tol0.1 tol0.01; do
  for j in $D/$v/jobs_*.tsv; do
    while [ $(jobs -r | wc -l) -ge 6 ]; do /bin/sleep 5; done
    env NL_RELTOL_SCALE=${v#tol} NL_MAX_WALL_SEC=7200 WM_SRC_DIR=$C/wm_qss/src NL_GW_KERR_DIR=$C/gw_kerr_n9 OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1 julia --project=$C/wm_env e36_wm_batch.jl $j > ${j%.tsv}.log 2>&1 &
  done
done
wait; date; for f in $D/*/*/run.log; do echo "$f $(grep '^Final' $f)"; done
