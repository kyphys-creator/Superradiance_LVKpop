#!/bin/zsh
# E85: averaged jumps without quasi-steady stretches (NL_QSS=0), on (truth) the remaining nodes of e85_truth_nodes.npy and
# (isol) nodes of job 5135330 that differ from both neighbours or gained mass. 4 h cap per node, 6 processes.
cd /Users/koichiromacstudio/Documents/Claude/Superradiance_LVKpop/research/calc
C=$PWD/../../Refs/code; D=$PWD/out/work/wm_noqss
~/miniforge3/bin/python3 - <<'PY'
import os, numpy as np, wmtab
D = os.path.abspath(os.path.join("out", "work", "wm_noqss")); os.makedirs(D, exist_ok=True)
done = {(1,40,12,21,0),(1,40,10,21,1),(1,40,8,21,0),(1,40,22,17,0),(1,40,14,21,0),(1,40,18,19,1)}
T = [k for k in (tuple(int(x) for x in k) for k in np.load("out/work/e85_truth_nodes.npy")) if k not in done]
I = [(1,41,4,15,0),(1,41,6,14,0),(1,42,15,13,0),(1,42,1,15,1),(1,42,8,15,1),(1,41,9,17,0),(1,42,9,18,0),(1,40,13,17,0),(1,40,4,16,0),(1,36,20,20,0),(1,36,14,20,0),(1,35,2,20,1)]
K = I + T
for i in range(6):
    with open(os.path.join(D, "jobs_%d.tsv" % i), "w") as fh:
        for k in K[i::6]:
            fh.write("\t".join(wmtab.node_args(k, os.path.join(D, wmtab.node_tag(k)))) + "\n")
PY
for i in 0 1 2 3 4 5; do
  env NL_AVG=1 NL_QSS=0 NL_AVG_TFAC=0.01 NL_AVG_DCHI=1e-4 NL_T_REBASE=1 NL_MAX_WALL_SEC=14400 WM_SRC_DIR=$C/wm_qss/src NL_GW_KERR_DIR=$C/gw_kerr_n9 OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1 julia --project=$C/wm_env e36_wm_batch.jl $D/jobs_$i.tsv > $D/b$i.log 2>&1 &
done
wait; date
