#!/bin/zsh
# E85: six nodes where the modified integration picks the wrong end state. noqss: averaged jumps only;
# keeposc: quasi-steady stretches hand the oscillation back to the solver (NL_QSS_KEEPOSC, copy wm_qss2).
cd /Users/koichiromacstudio/Documents/Claude/Superradiance_LVKpop/research/calc
C=$PWD/../../Refs/code; D=$PWD/out/work/wm_fix
~/miniforge3/bin/python3 - <<'PY'
import os, wmtab
D = os.path.abspath(os.path.join("out", "work", "wm_fix"))
K = [(1,40,12,21,0),(1,40,10,21,1),(1,40,8,21,0),(1,40,22,17,0),(1,40,14,21,0),(1,40,18,19,1)]
for v in ("noqss", "keeposc"):
    os.makedirs(os.path.join(D, v), exist_ok=True)
    for i in range(3):
        with open(os.path.join(D, v, "jobs_%d.tsv" % i), "w") as fh:
            for k in K[i::3]:
                fh.write("\t".join(wmtab.node_args(k, os.path.join(D, v, wmtab.node_tag(k)))) + "\n")
PY
E=(NL_AVG=1 NL_AVG_TFAC=0.01 NL_QSS_TFAC=0.01 NL_AVG_DCHI=1e-4 NL_T_REBASE=1 NL_MAX_WALL_SEC=14400 WM_SRC_DIR=$C/wm_qss2/src NL_GW_KERR_DIR=$C/gw_kerr_n9 OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1)
for i in 0 1 2; do
  env $E NL_QSS=0 julia --project=$C/wm_env e36_wm_batch.jl $D/noqss/jobs_$i.tsv > $D/noqss/b$i.log 2>&1 &
  env $E NL_QSS=1 NL_QSS_KEEPOSC=1 julia --project=$C/wm_env e36_wm_batch.jl $D/keeposc/jobs_$i.tsv > $D/keeposc/b$i.log 2>&1 &
done
wait; date
