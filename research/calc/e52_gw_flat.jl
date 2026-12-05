# E52: 平らな時空の重力波の一覧を、公開コードの道具 gw_build_nr_table で n <= N の準位について作る(出力はリポジトリの外)。E50 の e50_gw_flat9.jl の N を引数にしたもの。
# 実行: julia --project=<Refs/code/wm_env> e52_gw_flat.jl <Refs/code/wm_zerofix/src> <N> <出力のファイル>
include(joinpath(ARGS[1], "Numerics/gw_rates.jl"))
const N = parse(Int, ARGS[2])
println("N=", N, " states=", length(gw_state_list(N))); flush(stdout)
t = @elapsed gw_build_nr_table(N; path=ARGS[3], verbose=false)
println("N=", N, " t=", round(t, digits=1), " s lines=", countlines(ARGS[3]))
