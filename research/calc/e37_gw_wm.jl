# E37: 公開コード(Refs/code/Axion_SR)の、平らな時空の重力波の率(消滅の主要項の係数、遷移の多重極の係数、準位の振動数)を、
# 公開コードの関数を呼んで書き出す(このノートの独立な計算と比べるため)。公開コードのコードは写さない。書き出した値は
# out/work(git に入れない)に置き、リポジトリには比(このノートの値との比)だけを残す。
# 使い方: julia --project=Refs/code/wm_env research/calc/e37_gw_wm.jl <入力> <出力> <スピン> <alpha> [<alpha> ...]
#   入力: 1 行に準位の対「na la ma nb lb mb」。出力: 1 行に 1 項目、タブ区切り(種類、対、値)。
using OrdinaryDiffEq
import LinearSolve
if !isdefined(OrdinaryDiffEq, :LinearSolve)
    @eval OrdinaryDiffEq const LinearSolve = $LinearSolve
end
using Suppressor
const WM_SRC = joinpath(@__DIR__, "..", "..", "Refs", "code", "Axion_SR", "src")
const INP = abspath(ARGS[1]); const OUTP = abspath(ARGS[2])
const SPIN = parse(Float64, ARGS[3]); const ALPHAS = parse.(Float64, ARGS[4:end])
cd(joinpath(WM_SRC, "Nlevels_Runs"))
@suppress include(joinpath(WM_SRC, "super_rad.jl"))
open(OUTP, "w") do io
    println(io, "alphas\t", join(ALPHAS, " "), "\tspin\t", SPIN)
    for line in filter(!isempty, readlines(INP))
        v = parse.(Int, split(line))
        sa = (v[1], v[2], v[3]); sb = (v[4], v[5], v[6])
        tag = join(v, " ")
        lit = gw_literature_annihilation(sa, sb)
        println(io, "ann_literature\t", tag, "\t", lit === nothing ? "none" : string(lit[1], " ", lit[2]))
        C, p = gw_annihilation_leading(sa, sb)
        println(io, "ann_leading\t", tag, "\t", C, " ", p)
        println(io, "ann_flat\t", tag, "\t", join([gw_annihilation_rate_flat(sa, sb, α) for α in ALPHAS], " "))
        if sa != sb
            for c in gw_transition_channels(sa, sb)
                println(io, "tr_channel\t", tag, "\t", c[1], " ", String(c[2]), " ", c[3])
            end
        end
        println(io, "omega_a\t", tag, "\t", join([gw_omega(sa..., α, SPIN) for α in ALPHAS], " "))
        println(io, "omega_b\t", tag, "\t", join([gw_omega(sb..., α, SPIN) for α in ALPHAS], " "))
    end
end
println("wrote ", OUTP)
