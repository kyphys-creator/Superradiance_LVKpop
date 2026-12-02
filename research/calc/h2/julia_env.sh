#!/bin/bash
# Hoffman2 で、公開コード(Witte & Mummery の Axion_SR)を動かす Julia の環境を作る(計算ノードで。ログインノードでは動かさない)。
#   sbatch --time=2:00:00 --mem=16G --cpus-per-task=4 --ntasks=1 --output=$SCRATCH/srlvk/julia_env_%j.out h2/julia_env.sh
# 環境は $HOME/wm/env(Project.toml だけを送る。Manifest は Mac Studio の Julia 1.12 のものなので送らず、ここの Julia で解き直す)。
# パッケージは $HOME/.julia に入る($SCRATCH には置かない)。モジュールはジョブの中で読み込む。
set -u
if ! type module >/dev/null 2>&1; then . /etc/profile.d/modules.sh 2>/dev/null || true; fi
module purge >/dev/null 2>&1
module load julia/1.11.1
echo "=== $(hostname) $(date '+%F %T') $(julia --version)"
export JULIA_NUM_THREADS=4
julia --project="$HOME/wm/env" -e 'using Pkg; Pkg.instantiate(); Pkg.precompile(); Pkg.status()'
rc=$?
du -sh "$HOME/.julia" 2>/dev/null; find "$HOME/.julia" -type f | wc -l
echo "=== end $(date '+%F %T') exit $rc"
exit $rc
