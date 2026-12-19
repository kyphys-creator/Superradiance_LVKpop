#!/bin/zsh
# E85: can the unmodified solver finish the nodes near a change of state if it is simply given more time? 10 h cap.
cd /Users/koichiromacstudio/Documents/Claude/Superradiance_LVKpop/research/calc
C=$PWD/../../Refs/code; D=$PWD/out/work/wm_origlong
~/miniforge3/bin/python3 - <<'PY'
import os, wmtab
D = os.path.abspath(os.path.join("out", "work", "wm_origlong")); os.makedirs(D, exist_ok=True)
for i, k in enumerate([(1,42,15,18,0),(1,42,8,15,1),(1,41,9,17,0),(1,40,13,17,0),(1,40,4,16,0)]):
    open(os.path.join(D, "jobs_%d.tsv" % i), "w").write("\t".join(wmtab.node_args(k, os.path.join(D, wmtab.node_tag(k)))) + "\n")
PY
for i in 0 1 2 3 4; do
  env NL_MAX_WALL_SEC=36000 WM_SRC_DIR=$C/wm_qss/src NL_GW_KERR_DIR=$C/gw_kerr_n9 OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1 julia --project=$C/wm_env e36_wm_batch.jl $D/jobs_$i.tsv > $D/b$i.log 2>&1 &
done
wait; date
