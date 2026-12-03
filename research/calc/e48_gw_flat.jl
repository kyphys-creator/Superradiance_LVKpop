# E48: 平らな時空の重力波の一覧を公開コードの道具で作り直し、時間を見る。出力は ARGS[2] のフォルダ(リポジトリの外)。
# 実行: julia --project=<Refs/code/wm_env> e48_gw_flat.jl <Refs/code/wm_zerofix/src> out/work/e48 > out/work/e48/gw_flat.log
include(joinpath(ARGS[1], "Numerics/gw_rates.jl"))
for N in (5, 6, 7)
    p = joinpath(ARGS[2], "gw_nr_test_Nmax_$(N).txt")
    t = @elapsed gw_build_nr_table(N; path=p, verbose=false)
    println("N=", N, " states=", length(gw_state_list(N)), " t=", round(t, digits=1), " s  lines=", countlines(p)); flush(stdout)
end
println("N=9 states=", length(gw_state_list(9)))
