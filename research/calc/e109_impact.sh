#!/bin/zsh
# E109: 質量のスケールの確かめ(M = 10・60 Msun の 4 本)を公開コード(表と同じ src wm_n9)で解く。 e109_impact.sh <1 点の上限の秒>
cd ${0:A:h}
C=$PWD/../../Refs/code; D=$PWD/out/work/e109_mass
for i in 0 1 2 3; do
  env NL_MAX_WALL_SEC=$1 WM_SRC_DIR=$C/wm_n9/src NL_GW_KERR_DIR=$C/gw_kerr_n9 OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1 julia --project=$C/wm_env e36_wm_batch.jl $D/jobs_$i.tsv > $D/b$i.log 2>&1 &
done
wait; date
