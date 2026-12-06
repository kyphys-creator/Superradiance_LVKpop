#!/bin/bash
# 表の全部の節の一覧を作る(Hoffman2 の計算ノードで。本番を投げる前に一度だけ)。
#   sbatch --time=0:30:00 --mem=4G --cpus-per-task=1 --ntasks=1 --output=$SCRATCH/srlvk/wm_plan_%j.out h2/wm_plan.sh <名前>
set -u
source "$HOME/Superradiance_LVKpop/research/calc/h2/env.sh"
cd "$HOME/Superradiance_LVKpop/research/calc"
out=$SCRATCH/srlvk/$1
test -f "$out/build8_nodes.npy" && { echo "already planned: $out/build8_nodes.npy"; exit 1; }
python wmtab.py plan "$out"
python -c "import numpy as np,sys; a=np.load(sys.argv[1]); print('nodes', a.shape, 'first', a[0].tolist())" "$out/build8_nodes.npy"
