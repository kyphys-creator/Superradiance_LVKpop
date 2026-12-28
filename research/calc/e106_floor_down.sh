#!/bin/zsh
# E106: 10 点を、種は量子 1 個のまま、下限だけを 0.1・0.01・0.001・1e-6 倍にして解く。 e106_floor_down.sh <1 点の上限の秒> <並べる数>
# 写しのコードの倍率: NL_SEED_SCALE は下限と種の両方、NL_SEED_ONLY は種だけにかかる。
cd ${0:A:h}
C=$PWD/../../Refs/code
n=0
for fs in "0.1 10" "0.01 100" "0.001 1000" "1e-6 1e6"; do
  a=(${=fs}); D=$PWD/out/work/e106_floor/f$a[1]
  for i in 0 1 2 3 4; do
    [[ -s $D/jobs_$i.tsv && ! -s $D/b$i.log ]] || continue
    env NL_SEED_SCALE=$a[1] NL_SEED_ONLY=$a[2] NL_MAX_WALL_SEC=$1 WM_SRC_DIR=$C/wm_seed/src NL_GW_KERR_DIR=$C/gw_kerr_n9 OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1 julia --project=$C/wm_env e36_wm_batch.jl $D/jobs_$i.tsv > $D/b$i.log 2>&1 &
    n=$((n+1)); (( n % $2 == 0 )) && { wait; echo "$n done $(date)"; }
  done
done
wait; echo "all done $(date)"
