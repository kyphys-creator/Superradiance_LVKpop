#!/bin/zsh
# E101: E100 の走査の 10 点を、解き手の許容誤差の倍率 1・0.1・0.01 で解く(時間積分はそのまま)。 e101_branch_tol.sh <1 点の上限の秒>
cd ${0:A:h}
C=$PWD/../../Refs/code
for s in 1 0.1 0.01; do
  D=$PWD/out/work/e101_tol/t$s
  for i in 0 1 2 3 4; do
    [[ -s $D/jobs_$i.tsv ]] || continue
    env NL_RELTOL_SCALE=$s NL_MAX_WALL_SEC=$1 WM_SRC_DIR=$C/wm_qss/src NL_GW_KERR_DIR=$C/gw_kerr_n9 OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1 julia --project=$C/wm_env e36_wm_batch.jl $D/jobs_$i.tsv > $D/b$i.log 2>&1 &
  done
  wait; echo "tol $s done $(date)"
done
