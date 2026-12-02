# E40: 公開コード(Refs/code/Axion_SR)の Teukolsky の表のうち、欠けている準位の対の分を、公開コードの作り手(Numerics/gw_kerr_build.jl の
# gw_kerr_build_channel)をそのまま呼んで作る。公開コードのコードは写さない。作った表は Refs/code/gw_kerr_ext(git に入れない)に置く
# (公開コードに付いてきた表はそのままにして、別の場所に写しと新しい表を並べる。解くときは環境変数 NL_GW_KERR_DIR でそこを指す)。
# 使い方: julia --project=Refs/code/wm_env research/calc/e40_gw_kerr_build.jl <出力の場所> <対の一覧>
#   一覧は 1 行に「tr|ann na la ma nb lb mb」。格子と設定は公開コードの既定(alpha と スピンの格子、lmax、地平線への流れも計算)。
using OrdinaryDiffEq
import LinearSolve
if !isdefined(OrdinaryDiffEq, :LinearSolve)
    @eval OrdinaryDiffEq const LinearSolve = $LinearSolve
end
using Suppressor
const WM_SRC = joinpath(@__DIR__, "..", "..", "Refs", "code", "Axion_SR", "src")
const OUTDIR = abspath(ARGS[1]); const LIST = abspath(ARGS[2])
cd(joinpath(WM_SRC, "Nlevels_Runs"))
@suppress include(joinpath(WM_SRC, "super_rad.jl"))
isdefined(Main, :gw_kerr_build_channel) || @suppress include(joinpath(WM_SRC, "Numerics", "gw_kerr_build.jl"))
mkpath(OUTDIR)
for line in filter(!isempty, readlines(LIST))
    f = split(line)
    kind = Symbol(f[1]); v = parse.(Int, f[2:7])
    sa = (v[1], v[2], v[3]); sb = (v[4], v[5], v[6])
    path = joinpath(OUTDIR, gw_kerr_table_name(kind, sa, sb))
    t0 = time()
    try
        gw_kerr_build_channel(kind, sa, sb; path=path, verbose=false)
        println("done ", line, " ", round(time() - t0, digits=1), " s"); flush(stdout)
    catch e
        println("error ", line, " ", sprint(showerror, e)[1:min(end, 200)]); flush(stdout)
    end
end
