#!/bin/bash
# Hoffman2 で、公開コード(Witte & Mummery の Axion_SR)を動かす Julia の環境を作る(計算ノードで。ログインノードでは動かさない)。
#   sbatch --time=2:00:00 --mem=16G --cpus-per-task=4 --ntasks=1 --output=$SCRATCH/srlvk/julia_env_%j.out h2/julia_env.sh [環境の場所]
# 環境は、引数がなければ $HOME/wm/env(Project.toml だけを送り、ここの Julia で解いたもの。OrdinaryDiffEq が 7 系になり、公開コードの
# 解き方 RadauIIA5 が読めないので、表づくりには使えない。重力波の表づくり gwkerr_* はこれを使う)。
# 表づくり(wm_*)は $HOME/wm/env611: Mac Studio の Refs/code/wm_env の Project.toml(主なパッケージの版を [compat] で固定)と
# Manifest.toml を送り、ここの Julia で Pkg.resolve() する(Manifest の版をできるだけ保つ)。解いたあとの全パッケージの版を
# <環境>/versions.txt に書く(Mac Studio の Manifest と比べるため)。
# パッケージは $HOME/.julia に入る($SCRATCH には置かない)。モジュールはジョブの中で読み込む。
set -u
if ! type module >/dev/null 2>&1; then . /etc/profile.d/modules.sh 2>/dev/null || true; fi
module purge >/dev/null 2>&1
module load julia/1.11.1
echo "=== $(hostname) $(date '+%F %T') $(julia --version)"
export JULIA_NUM_THREADS=4
envdir=${1:-$HOME/wm/env}
echo "=== env $envdir"
# 引数つき(表づくりの環境)のときは、どの CPU の計算ノードでも同じ事前コンパイルを使えるように、複数の的を指定する(wm_array.sh と同じ値)
if [ $# -ge 1 ]; then
    export JULIA_CPU_TARGET="generic;sandybridge,-xsaveopt,clone_all;haswell,-rdrnd,base(1);x86-64-v4,-rdrnd,base(1)"
    echo "=== JULIA_CPU_TARGET $JULIA_CPU_TARGET  cpu $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs)"
fi
# ほかの版の Julia の Manifest があると、--project のままでは Pkg 自身が読めない。先に、標準ライブラリだけの読み込み道で解き直す
if [ -f "$envdir/Manifest.toml" ] && ! grep -q "^julia_version = \"$(julia --version | awk '{print $3}')\"" "$envdir/Manifest.toml"; then
    JULIA_LOAD_PATH=@stdlib julia --startup-file=no -e 'using Pkg; Pkg.activate(ARGS[1]); Pkg.resolve()' "$envdir" || { echo "=== resolve failed"; exit 3; }
fi
julia --project="$envdir" -e 'using Pkg
Pkg.instantiate(); Pkg.precompile(); Pkg.status()
open(joinpath(dirname(Base.active_project()), "versions.txt"), "w") do io
    for (u, p) in sort(collect(Pkg.dependencies()), by = x -> x[2].name)
        println(io, p.name, " ", p.version === nothing ? "stdlib" : string(p.version))
    end
end'
rc=$?
[ $rc -eq 0 ] && julia --project="$envdir" -e 'using OrdinaryDiffEq; println("RadauIIA5 defined: ", isdefined(Main, :RadauIIA5))'
du -sh "$HOME/.julia" 2>/dev/null; find "$HOME/.julia" -type f | wc -l
echo "=== end $(date '+%F %T') exit $rc"
exit $rc
