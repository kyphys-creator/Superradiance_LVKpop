# E49: 公開コードの eigensys_Cheby を、手がかり(実部だけ)を渡して 1 点ずつ呼ぶ(ファイルは書かない)。
# 入力の行: n l m alpha a wR_guess。 実行: julia --project=<wm_env> e49_sr_guided.jl <wm_zerofix/src> <points file> [L] > log
src = ARGS[1]
cd(src)
include(joinpath(src, "solve_sr_rates.jl"))
include(joinpath(src, "Core/constants.jl"))
Lc = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 4      # 角度の打ち切り。l >= 5 の準位は 4 では虚部が 0 で返るので 8
for ln in eachline(ARGS[2])
    p = split(ln)
    n, l, m = parse.(Int, p[1:3]); al, a, g = parse.(Float64, p[4:6])
    t = @elapsed begin
        wR, wI = eigensys_Cheby(1, a, al / (GNew * 1), n, l, m, debug=false, return_wf=false, Npoints=110, Iter=30, cvg_acc=1e-10, prec=200, sfty_run=false, L=Lc, nu_guess=g + 0.0im)
    end
    println("GUIDED ", n, " ", l, " ", m, " ", al, " ", a, " ", Float64(wR), " ", Float64(wI), " ", round(t, digits=1)); flush(stdout)
end
