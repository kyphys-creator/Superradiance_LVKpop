# E48: 公開コードの eigensys_Cheby を 1 点ずつ呼んで時間と値を見る(ファイルは書かない)。
# 実行: julia --project=<Refs/code/wm_env> e48_sr_time.jl <Refs/code/wm_zerofix/src> > out/work/e48/sr_time.log  (約 50 分、RSS 約 6 GB)
src = ARGS[1]
cd(src)
include(joinpath(src, "solve_sr_rates.jl"))
include(joinpath(src, "Core/constants.jl"))
using NPZ
function one(n, l, m, al, a; Np=110)
    t = @elapsed begin
        wR, wI = eigensys_Cheby(1, a, al / (GNew * 1), n, l, m, debug=false, return_wf=false, Npoints=Np, Iter=30, cvg_acc=1e-10, prec=200, sfty_run=true, L=8)
        global res = (Float64(wR), Float64(wI))
    end
    println("RES ", (n, l, m), " alpha=", al, " a=", a, " wR=", res[1], " wI=", res[2], " t=", round(t, digits=1), " s")
    flush(stdout)
    return res
end
# compare with a shipped table point for 833
P = npzread(joinpath(src, "rate_sve/Imag_ergC_pos_833.npz")); N = npzread(joinpath(src, "rate_sve/Imag_ergC_neg_833.npz"))
i, j = 46, 38
al, a = P[i, j, 1], P[i, j, 2]
println("TABLE 833 alpha=", al, " a=", a, " pos=", P[i, j, 3], " neg=", N[i, j, 3]); flush(stdout)
one(8, 3, 3, al, a)
one(9, 3, 3, al, a)
one(9, 1, 1, 0.2, 0.9)
