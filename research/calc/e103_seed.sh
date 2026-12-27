#!/bin/zsh
# E103: E101 と同じ 10 点を、種の大きさの倍率 0.5・1・2・4・10・100 で解く(解き方は表と同じ)。 e103_seed.sh <1 点の上限の秒>
cd ${0:A:h}
C=$PWD/../../Refs/code
for s in 1 2 0.5 4 10 100; do
  D=$PWD/out/work/e103_seed/s$s
  for i in 0 1 2 3 4; do
    [[ -s $D/jobs_$i.tsv ]] || continue
    env NL_SEED_SCALE=$s NL_MAX_WALL_SEC=$1 WM_SRC_DIR=$C/wm_seed/src NL_GW_KERR_DIR=$C/gw_kerr_n9 OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1 julia --project=$C/wm_env e36_wm_batch.jl $D/jobs_$i.tsv > $D/b$i.log 2>&1 &
  done
  wait; echo "seed $s done $(date)"
done
