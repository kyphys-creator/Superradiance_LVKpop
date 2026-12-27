#!/bin/zsh
# E102: 枝の行き来の広がりを見る点を公開コード(元の解き方、切り替えなし、表と同じ src wm_n9)で直接解く。 e102_branch_extent.sh <round> <1 点の上限の秒>
cd ${0:A:h}
C=$PWD/../../Refs/code; D=$PWD/out/work/e102_ext/jobs/r$1
for i in 0 1 2 3 4; do
  [[ -s $D/jobs_$i.tsv ]] || continue
  env NL_MAX_WALL_SEC=$2 WM_SRC_DIR=$C/wm_n9/src NL_GW_KERR_DIR=$C/gw_kerr_n9 OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1 julia --project=$C/wm_env e36_wm_batch.jl $D/jobs_$i.tsv > $D/b$i.log 2>&1 &
done
wait; date
