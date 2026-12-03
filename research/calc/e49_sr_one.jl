# E49: 公開コードの eigensys_Cheby を 1 点だけ呼ぶ(ファイルは書かない)。手がかり(nu_guess)は渡さない。
# 実行: julia --project=<Refs/code/wm_env> e49_sr_one.jl <Refs/code/wm_zerofix/src> n l m alpha a Np L >> out/work/e49/sr_one.log
src = ARGS[1]
n, l, m = parse.(Int, ARGS[2:4]); al, a = parse.(Float64, ARGS[5:6]); Np, Lc = parse.(Int, ARGS[7:8])
cd(src)
include(joinpath(src, "solve_sr_rates.jl"))
include(joinpath(src, "Core/constants.jl"))
t = @elapsed begin
    wR, wI = eigensys_Cheby(1, a, al / (GNew * 1), n, l, m, debug=false, return_wf=false, Npoints=Np, Iter=30, cvg_acc=1e-10, prec=200, sfty_run=true, L=Lc)
end
println("ONE ", n, " ", l, " ", m, " alpha=", al, " a=", a, " Np=", Np, " L=", Lc, " wR=", Float64(wR), " wI=", Float64(wI), " t=", round(t, digits=1))
