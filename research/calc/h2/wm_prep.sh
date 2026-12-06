#!/bin/bash
# 表の節を公開コードで解く準備(Hoffman2 の計算ノードで。ログインノードでは動かさない)。
#   sbatch --time=1:00:00 --mem=6G --cpus-per-task=1 --ntasks=1 --output=$SCRATCH/srlvk/wm_prep_%j.out h2/wm_prep.sh <試しの場所>
# (1) $HOME/wm/wm_n9_src.tgz と gw_kerr_n9.tgz(Mac Studio から送ったもの)を $HOME/wm/n9 に展開する(すでにあれば飛ばす)
# (2) python の部品が読めるかを確かめる
# (3) <試しの場所>/build8_nodes.npy の最初の 1 節を解く(julia の環境で公開コードが動くかの確かめ)
set -u
smoke=$1
source "$HOME/Superradiance_LVKpop/research/calc/h2/env.sh"
module load julia/1.11.1
echo "=== wm_prep on $(hostname) ($(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs)) start $(date '+%F %T') $(julia --version)"
mkdir -p "$HOME/wm/n9"
cd "$HOME/wm/n9"
[ -d src/rate_sve ] || tar -xzf "$HOME/wm/wm_n9_src.tgz"
[ -d gw_kerr_n9 ] || tar -xzf "$HOME/wm/gw_kerr_n9.tgz"
echo "src files: $(find src -type f | wc -l)  kerr tables: $(ls gw_kerr_n9 | wc -l)  size: $(du -sh . | cut -f1)"
# 計算ノードの CPU は何種類もある。事前コンパイルの置き場を CPU の種類ごとに作り直さないように、Julia の配布版と同じ複数の的を指定する
# (環境づくり julia_env.sh と同じ値にすること。ちがうと、ジョブのたびに事前コンパイルをやり直す)
export JULIA_CPU_TARGET="generic;sandybridge,-xsaveopt,clone_all;haswell,-rdrnd,base(1);x86-64-v4,-rdrnd,base(1)"
export WMTAB_SRC="$HOME/wm/n9/src" WMTAB_KDIR="$HOME/wm/n9/gw_kerr_n9" WMTAB_ENV="$HOME/wm/env611"
export WMTAB_JULIA_VERSION="$(julia --version | awk '{print $3}')" JULIA_NUM_THREADS=1
cd "$HOME/Superradiance_LVKpop/research/calc"
python -c "import wmtab, json; print('code', json.dumps(wmtab.code_hashes()))" || exit 2
n=$(python -c "import numpy as np,sys; print(len(np.load(sys.argv[1])))" "$smoke/build8_nodes.npy")
WMTAB_WALL=300 python h2/run.py buildwm 1 "$n" "$smoke"
rc=$?
python -c "
import reftab8 as R, sys, glob
for f in glob.glob(sys.argv[1] + '/build8_0*.npz'):
    for k, v in R._unpack(f).items():
        print('node', k, 'status', v['status'], 'tau_valid', v['tau_valid'], 'reason', v['reason'], 'secs', v['secs'])
" "$smoke"
echo "=== peak memory (cgroup): $(cat /sys/fs/cgroup/$(cut -d: -f3 /proc/self/cgroup | head -1)/memory.peak 2>/dev/null || echo unknown)"
echo "=== end $(date '+%F %T') exit $rc"
exit $rc
