#!/bin/zsh
# E85: node (1,40,18,19,1), where even the run without quasi-steady stretches ends in the other state: unmodified at tolerance x1, x0.1 and f +-0.5%.
cd /Users/koichiromacstudio/Documents/Claude/Superradiance_LVKpop/research/calc
C=$PWD/../../Refs/code; D=$PWD/out/work/wm_tol40b
~/miniforge3/bin/python3 - <<'PY'
import os, wmtab
D = os.path.abspath(os.path.join("out", "work", "wm_tol40b")); k = (1, 40, 18, 19, 1); os.makedirs(D, exist_ok=True)
for tag, fac in (("t1", 1), ("t0.1", 1), ("t1_fm", 0.995), ("t1_fp", 1.005)):
    a = wmtab.node_args(k, os.path.join(D, tag)); i = a.index("--f_a") + 1; a[i] = "%.6e" % (float(a[i]) * fac)
    open(os.path.join(D, tag + ".tsv"), "w").write("\t".join(a) + "\n")
PY
for j in $D/*.tsv; do v=${${j:t}%.tsv}; s=${${v#t}%_*}
  env NL_RELTOL_SCALE=$s NL_MAX_WALL_SEC=21600 WM_SRC_DIR=$C/wm_qss/src NL_GW_KERR_DIR=$C/gw_kerr_n9 OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1 julia --project=$C/wm_env e36_wm_batch.jl $j > ${j%.tsv}.log 2>&1 &
done
wait; date; grep -H '^Final' $D/*/run.log
