#!/bin/zsh
# E85: fine scan in f at alpha idx 42, spin idx 9 (1 Msun), where unmodified table nodes alternate between two end states.
# orig: unmodified; orig_tol: unmodified with relative tolerance x0.1; mod: modified, tight limits.
cd /Users/koichiromacstudio/Documents/Claude/Superradiance_LVKpop/research/calc
C=$PWD/../../Refs/code; D=$PWD/out/work/wm_fscan2
~/miniforge3/bin/python3 - <<'PY'
import os, numpy as np, wmtab
D = os.path.abspath(os.path.join("out", "work", "wm_fscan2"))
lf = np.round(np.arange(11.95, 12.5501, 0.05), 3)
for v in ("orig", "orig_tol", "mod"):
    for i in range(2):
        os.makedirs(os.path.join(D, v), exist_ok=True)
        with open(os.path.join(D, v, "jobs_%d.tsv" % i), "w") as fh:
            for x in lf[i::2]:
                a = wmtab.node_args((1, 42, 9, 17, 0), os.path.join(D, v, "lf%.3f" % x))
                a[a.index("--f_a") + 1] = "%.6e" % (10 ** x)
                fh.write("\t".join(a) + "\n")
PY
E=(WM_SRC_DIR=$C/wm_qss/src NL_GW_KERR_DIR=$C/gw_kerr_n9 OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1)
for i in 0 1; do
  env $E NL_MAX_WALL_SEC=900 julia --project=$C/wm_env e36_wm_batch.jl $D/orig/jobs_$i.tsv > $D/orig/b$i.log 2>&1 &
  env $E NL_RELTOL_SCALE=0.1 NL_MAX_WALL_SEC=900 julia --project=$C/wm_env e36_wm_batch.jl $D/orig_tol/jobs_$i.tsv > $D/orig_tol/b$i.log 2>&1 &
  env $E NL_AVG=1 NL_QSS=1 NL_AVG_TFAC=0.01 NL_QSS_TFAC=0.01 NL_AVG_DCHI=1e-4 NL_T_REBASE=1 NL_MAX_WALL_SEC=3600 julia --project=$C/wm_env e36_wm_batch.jl $D/mod/jobs_$i.tsv > $D/mod/b$i.log 2>&1 &
done
wait; date
