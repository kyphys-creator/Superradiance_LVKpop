#!/bin/zsh
# E105: 10 点を、種だけ・下限だけをそろって動かして解く。 e105_seed_floor.sh <1 点の上限の秒> <並べる数>
# 写しのコードの倍率: NL_SEED_SCALE は下限と種の両方、NL_SEED_ONLY は種だけにかかる。種 s・下限 f は NL_SEED_SCALE=f、NL_SEED_ONLY=s/f。
cd ${0:A:h}
C=$PWD/../../Refs/code
n=0
for sf in "2 1 2" "1 0.5 2" "1 2 0.5" "4 1 4" "10 1 10" "100 1 100"; do
  a=(${=sf}); D=$PWD/out/work/e105_sf/s$a[1]_f$a[2]
  for i in 0 1 2 3 4; do
    [[ -s $D/jobs_$i.tsv && ! -s $D/b$i.log ]] || continue
    env NL_SEED_SCALE=$a[2] NL_SEED_ONLY=$a[3] NL_MAX_WALL_SEC=$1 WM_SRC_DIR=$C/wm_seed/src NL_GW_KERR_DIR=$C/gw_kerr_n9 OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1 julia --project=$C/wm_env e36_wm_batch.jl $D/jobs_$i.tsv > $D/b$i.log 2>&1 &
    n=$((n+1)); (( n % $2 == 0 )) && { wait; echo "$n done $(date)"; }
  done
done
wait; echo "all done $(date)"
