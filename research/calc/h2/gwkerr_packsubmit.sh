#!/bin/bash
# 並べて流す形の表づくりのジョブ配列を投げる(Hoffman2 のログインノードで)。
#   gwkerr_packsubmit.sh <名前> <一覧> <本数> [1 本に並べる数=28] [time=24:00:00] [1 個あたりのメモリ GB=6] [消滅の alpha の下限=0.15]
# 1 本は NW コア・NW x 6 GB(1 表の最大は実測 4.7 GB)。28 個なら 168 GB で、36 コア・177 GB のノードに入る。
set -euo pipefail
name=$1; list=$2; ntask=$3; nw=${4:-28}; time=${5:-24:00:00}; gb=${6:-6}; amin=${7:-0.15}
dir=$SCRATCH/srlvk/$name
mkdir -p "$dir/log" "$dir/tables"
sbatch --job-name="gwk_$name" --array="1-$ntask" --time="$time" --mem="$(( nw * gb ))G" --cpus-per-task="$nw" --ntasks=1 \
       --output="$dir/log/%A_%a.out" "$dir/gwkerr_pack.sh" "$dir" "$list" "$ntask" "$nw" "$amin"
