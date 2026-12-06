#!/bin/bash
# 表の節を公開コードで解くジョブ配列を投げる(Hoffman2 のログインノードで)。
#   [WMTAB_WALL=<1 節の上限の秒>] [WMTAB_ARRAY=<配列の範囲。例 1-5>] [WMTAB_CONSTRAINT=<CPU の種類>] h2/wm_submit.sh <名前> <本数> [time=24:00:00] [mem=4G] [cpus=1]
# WMTAB_ARRAY: 全部の本のうち一部だけを投げる(試し、投げ足し。本数は変えない)。指定しなければ 1-<本数>。
# WMTAB_CONSTRAINT: 計算ノードの CPU の種類を限る(sbatch --constraint。例 "intel-gold-6140|intel-gold-6240|intel-gold-6442Y|intel-xeon6-6736P")。
# 先に、計算ノードで python wmtab.py plan $SCRATCH/srlvk/<名前> [pilot] を済ませておく(build8_nodes.npy)。
# 1 本は cpus 本の julia(1 本 約 2 GB)。作法は submit.sh と同じ(--mem を必ず書く、24 時間まで、配列は 1000 まで)。
# 投げ直せば続きから解く(本数は変えない)。
set -euo pipefail
name=$1; ntask=$2; time=${3:-24:00:00}; mem=${4:-4G}; cpus=${5:-1}
out=$SCRATCH/srlvk/$name
test -f "$out/build8_nodes.npy" || { echo "no $out/build8_nodes.npy (run wmtab.py plan first)"; exit 1; }
mkdir -p "$out/log"
here=$(cd "$(dirname "$0")" && pwd)
sbatch --job-name="wm_$name" --array="${WMTAB_ARRAY:-1-$ntask}" ${WMTAB_CONSTRAINT:+--constraint="$WMTAB_CONSTRAINT"} --time="$time" --mem="$mem" --cpus-per-task="$cpus" --ntasks=1 \
       --output="$out/log/%A_%a.out" "$here/wm_array.sh" "$ntask" "$out"
