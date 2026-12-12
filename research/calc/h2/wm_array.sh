#!/bin/bash
# 表の節を公開コードで解くジョブ配列の 1 本(wm_submit.sh から sbatch で投げる)。 wm_array.sh <本数> <out_dir>
# python(~/envs/srlvk)が julia(モジュール julia/1.11.1、環境 $HOME/wm/env611)を動かす。入力は $HOME/wm/n9(公開コードの src の写しと
# Teukolsky の表。Mac Studio の Refs/code/wm_n9/src と gw_kerr_n9 を送ったもの)。公開コードの出力は計算ノードの $TMPDIR に置き、
# 節の結果に直したら消す。終了の合図(SIGTERM)は python に渡し、保存し終わるのを待つ(array.sh と同じ)。
set -u
ntask=$1; out=$2
source "$HOME/Superradiance_LVKpop/research/calc/h2/env.sh"
module load julia/1.11.1
# 計算ノードの CPU は何種類もある。事前コンパイルの置き場を CPU の種類ごとに作り直さないように、Julia の配布版と同じ複数の的を指定する
# (環境づくり julia_env.sh と同じ値にすること。ちがうと、ジョブのたびに事前コンパイルをやり直す)
export JULIA_CPU_TARGET="generic;sandybridge,-xsaveopt,clone_all;haswell,-rdrnd,base(1);x86-64-v4,-rdrnd,base(1)"
# WMTAB_SRC_DIR: 公開コードの src の別の写し(手元で切り替えを足した写しを使うとき。既定は元のままの $HOME/wm/n9/src)。NL_* の切り替えは投げるときの環境から渡る
export WMTAB_SRC="${WMTAB_SRC_DIR:-$HOME/wm/n9/src}" WMTAB_KDIR="$HOME/wm/n9/gw_kerr_n9" WMTAB_ENV="$HOME/wm/env611"
export WMTAB_JULIA_VERSION="$(julia --version | awk '{print $3}')"
export JULIA_NUM_THREADS=1
cd "$HOME/Superradiance_LVKpop/research/calc"
echo "=== buildwm $SLURM_ARRAY_TASK_ID/$ntask job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} on $(hostname) ($(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs)) julia $WMTAB_JULIA_VERSION TMPDIR ${TMPDIR:-unset} wall ${WMTAB_WALL:-900} start $(date '+%F %T')"
echo "=== src $WMTAB_SRC  switches: $(env | grep '^NL_' | sort | tr '\n' ' ')"
python h2/run.py buildwm "$SLURM_ARRAY_TASK_ID" "$ntask" "$out" &
pid=$!
trap 'echo "=== SIGTERM $(date "+%F %T"): passed to python, waiting for it to save"; kill -TERM "$pid" 2>/dev/null' TERM
wait "$pid"
rc=$?
while kill -0 "$pid" 2>/dev/null; do
    wait "$pid"
    rc=$?
done
echo "=== peak memory (cgroup): $(cat /sys/fs/cgroup/$(cut -d: -f3 /proc/self/cgroup | head -1)/memory.peak 2>/dev/null || echo unknown)"
echo "=== end $(date '+%F %T') exit $rc"
exit $rc
