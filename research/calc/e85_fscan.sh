#!/bin/zsh
# E85: fine scan in f between table nodes (alpha idx 42, spin idx 15, 1 Msun), unmodified (orig, 900 s cap per point)
# and modified tight (mod). Which of the two end states is reached?
cd /Users/koichiromacstudio/Documents/Claude/Superradiance_LVKpop/research/calc
C=$PWD/../../Refs/code; D=$PWD/out/work/wm_fscan
~/miniforge3/bin/python3 - <<'PY'
import os, numpy as np, wmtab
D = os.path.abspath(os.path.join("out", "work", "wm_fscan"))
lf = np.round(np.arange(12.50, 13.2501, 0.05), 3)
for v in ("orig", "mod"):
    for i in range(3):
        os.makedirs(os.path.join(D, v), exist_ok=True)
        with open(os.path.join(D, v, "jobs_%d.tsv" % i), "w") as fh:
            for x in lf[i::3]:
                a = wmtab.node_args((1, 42, 15, 19, 0), os.path.join(D, v, "lf%.3f" % x))
                a[a.index("--f_a") + 1] = "%.6e" % (10 ** x)
                fh.write("\t".join(a) + "\n")
PY
E=(WM_SRC_DIR=$C/wm_qss/src NL_GW_KERR_DIR=$C/gw_kerr_n9 OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1)
for i in 0 1 2; do
  env $E NL_MAX_WALL_SEC=900 julia --project=$C/wm_env e36_wm_batch.jl $D/orig/jobs_$i.tsv > $D/orig/b$i.log 2>&1 &
  env $E NL_AVG=1 NL_QSS=1 NL_AVG_TFAC=0.01 NL_QSS_TFAC=0.01 NL_AVG_DCHI=1e-4 NL_T_REBASE=1 NL_MAX_WALL_SEC=3600 julia --project=$C/wm_env e36_wm_batch.jl $D/mod/jobs_$i.tsv > $D/mod/b$i.log 2>&1 &
done
wait; date
