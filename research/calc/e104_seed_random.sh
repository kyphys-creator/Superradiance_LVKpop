#!/bin/zsh
# E104: 10 点を、準位ごとに独立な種で解く(系列 0.01・1・1mix、乱数の組は 16 通りずつ。済んだ組は飛ばす)。 e104_seed_random.sh <1 点の上限の秒> <並べる数> [乱数の組の番号 ...]
cd ${0:A:h}
C=$PWD/../../Refs/code
T=$1; P=$2; shift 2
RS=(${@:-$(seq 1 16)})
n=0
for r in $RS; do for e in 1mix 1 0.01; do
  D=$PWD/out/work/e104_seed/e$e/r$(printf %02d $r)
  [[ -s $D/jobs.tsv && ! -s $D/b.log ]] || continue
  env NL_SEED_RNG=$r NL_SEED_EPS=${e%mix} NL_SEED_MIX=${${e:#*mix}:+0}${${(M)e:#*mix}:+1} NL_MAX_WALL_SEC=$T WM_SRC_DIR=$C/wm_seed/src NL_GW_KERR_DIR=$C/gw_kerr_n9 OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1 julia --project=$C/wm_env e36_wm_batch.jl $D/jobs.tsv > $D/b.log 2>&1 &
  n=$((n+1)); (( n % P == 0 )) && { wait; echo "$n started and done $(date)"; }
done; done
wait; echo "all done $(date)"
