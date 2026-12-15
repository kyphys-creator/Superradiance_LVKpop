#!/bin/zsh
# E83: direct check of three nodes where the modified integration disagrees with the f^2 T scaling (2026-12-11).
# prod: production switches (reproduce). tight: jump limits 10 times smaller. orig: unmodified solver, 8 h wall.
cd /Users/koichiromacstudio/Documents/Claude/Superradiance_LVKpop/research/calc
C=$PWD/../../Refs/code; D=$PWD/out/work/wm_scalchk
~/miniforge3/bin/python3 - <<'PY'
import os, wmtab
D = os.path.join("out", "work", "wm_scalchk")
for v in ("prod", "tight", "orig"):
    for k in [(1, 36, 0, 20, 0), (1, 36, 4, 19, 0), (1, 33, 16, 20, 0)]:
        d = os.path.abspath(os.path.join(D, v)); os.makedirs(d, exist_ok=True)
        open(os.path.join(d, "jobs_%s.tsv" % wmtab.node_tag(k)), "w").write("\t".join(wmtab.node_args(k, os.path.join(d, wmtab.node_tag(k)))) + "\n")
PY
run() { v=$1; w=$2; shift 2
  for j in $D/$v/jobs_*.tsv; do
    env NL_MAX_WALL_SEC=$w WM_SRC_DIR=$C/wm_qss/src NL_GW_KERR_DIR=$C/gw_kerr_n9 OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1 "$@" julia --project=$C/wm_env e36_wm_batch.jl $j > ${j%.tsv}.log 2>&1 &
  done }
run prod 28800 NL_AVG=1 NL_QSS=1 NL_AVG_TFAC=0.1 NL_T_REBASE=1
run tight 28800 NL_AVG=1 NL_QSS=1 NL_AVG_TFAC=0.01 NL_QSS_TFAC=0.01 NL_AVG_DCHI=1e-4 NL_T_REBASE=1
run orig 28800
wait; date; cat $D/*/*/done.txt
