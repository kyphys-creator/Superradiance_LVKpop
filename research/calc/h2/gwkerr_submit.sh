#!/bin/bash
# 重力波の Teukolsky の表づくりのジョブ配列を投げる(Hoffman2 のログインノードで)。
#   gwkerr_submit.sh <名前> <一覧> <本数> [time=6:00:00] [mem=4G] [消滅の alpha の下限=0.15]
# 作法は submit.sh と同じ(--mem を必ず書く、24 時間まで、配列は 1000 まで、1 分以下の本を大量に流さない)。
set -euo pipefail
name=$1; list=$2; ntask=$3; time=${4:-6:00:00}; mem=${5:-4G}; amin=${6:-0.15}
dir=$SCRATCH/srlvk/$name
mkdir -p "$dir/log" "$dir/tables"
sbatch --job-name="gwk_$name" --array="1-$ntask" --time="$time" --mem="$mem" --cpus-per-task=1 --ntasks=1 \
       --output="$dir/log/%A_%a.out" "$dir/gwkerr_array.sh" "$dir" "$list" "$ntask" "$amin"
