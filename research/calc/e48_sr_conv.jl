# E48: 833 の 1 点で、点数 Np と角度の打ち切り L を変えて同じ値になるかを見る(ファイルは書かない)。
# 実行: julia --project=<Refs/code/wm_env> e48_sr_conv.jl <Refs/code/wm_zerofix/src> <Np> <L> >> out/work/e48/sr_conv.log  (Np L = 90 8、110 4)
src = ARGS[1]; Np = parse(Int, ARGS[2]); Lc = parse(Int, ARGS[3])
cd(src)
include(joinpath(src, "solve_sr_rates.jl"))
include(joinpath(src, "Core/constants.jl"))
al, a = 0.6900566494433891, 0.9473333333333334
t = @elapsed begin
    wR, wI = eigensys_Cheby(1, a, al / (GNew * 1), 8, 3, 3, debug=false, return_wf=false, Npoints=Np, Iter=30, cvg_acc=1e-10, prec=200, sfty_run=true, L=Lc)
end
println("RES 833 Np=", Np, " L=", Lc, " wR=", Float64(wR), " wI=", Float64(wI), " t=", round(t, digits=1))
