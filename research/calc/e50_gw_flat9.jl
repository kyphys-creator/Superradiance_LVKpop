# E50: 平らな時空の重力波の一覧を、公開コードの道具 gw_build_nr_table で n <= 9 の準位について作る(出力はリポジトリの外)。
# 実行: julia --project=<Refs/code/wm_env> e50_gw_flat9.jl <Refs/code/wm_zerofix/src> <出力のファイル>
include(joinpath(ARGS[1], "Numerics/gw_rates.jl"))
t = @elapsed gw_build_nr_table(9; path=ARGS[2], verbose=false)
println("N=9 states=", length(gw_state_list(9)), " t=", round(t, digits=1), " s lines=", countlines(ARGS[2]))
