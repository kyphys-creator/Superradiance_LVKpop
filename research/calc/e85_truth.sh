#!/bin/zsh
# E85: 28 nodes next to a change of state that the unmodified solver finished (out/work/e85_truth_nodes.npy, random, seed 85),
# re-solved with the modified integration (tight limits). Does it pick the same end state?
cd /Users/koichiromacstudio/Documents/Claude/Superradiance_LVKpop/research/calc
C=$PWD/../../Refs/code; D=$PWD/out/work/wm_truth
~/miniforge3/bin/python3 - <<'PY'
import os, numpy as np, wmtab
D = os.path.abspath(os.path.join("out", "work", "wm_truth")); os.makedirs(D, exist_ok=True)
K = [tuple(int(x) for x in k) for k in np.load("out/work/e85_truth_nodes.npy")]
for i in range(7):
    with open(os.path.join(D, "jobs_%d.tsv" % i), "w") as fh:
        for k in K[i::7]:
            fh.write("\t".join(wmtab.node_args(k, os.path.join(D, wmtab.node_tag(k)))) + "\n")
PY
for i in 0 1 2 3 4 5 6; do
  env NL_AVG=1 NL_QSS=1 NL_AVG_TFAC=0.01 NL_QSS_TFAC=0.01 NL_AVG_DCHI=1e-4 NL_T_REBASE=1 NL_MAX_WALL_SEC=14400 WM_SRC_DIR=$C/wm_qss/src NL_GW_KERR_DIR=$C/gw_kerr_n9 OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1 julia --project=$C/wm_env e36_wm_batch.jl $D/jobs_$i.tsv > $D/b$i.log 2>&1 &
done
wait; date
