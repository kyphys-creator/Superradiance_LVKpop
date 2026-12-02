# 重力波の Teukolsky の表を、公開コード(Witte & Mummery の Axion_SR)の作り手 gw_kerr_build_channel をそのまま呼んで作る(Hoffman2 のジョブ配列の 1 本)。
# e40_gw_kerr_build.jl と同じ呼び方で、ちがいは (1) 一覧のうち自分の受け持ち(行番号 mod 本数)だけを作る、(2) 消滅の表は alpha の下限を決められる、の二つ。
# 公開コードのコードは写さない。物理も格子の作り方も変えない(格子は公開コードの既定 gw_kerr_default_grid。消滅は alpha >= ANN_AMIN の行だけ)。
# 使い方: julia --project=<env> gwkerr_task.jl <公開コードの src> <出力の場所> <対の一覧> <番号(1 から)> <本数> [消滅の alpha の下限=0.03]
#   一覧は 1 行に「tr|ann na la ma nb lb mb」。できている表(行がそろったもの)は作り手が飛ばす(resume)。
# 消滅の alpha の下限の理由(E43): 消滅の表は alpha の小さい行が 1 行 30-970 秒かかり、しかも印が noisy で、公開コードが読むときに捨てる。
using OrdinaryDiffEq
import LinearSolve
if !isdefined(OrdinaryDiffEq, :LinearSolve)
    @eval OrdinaryDiffEq const LinearSolve = $LinearSolve
end
using Suppressor
const WM_SRC = abspath(ARGS[1]); const OUTDIR = abspath(ARGS[2]); const LIST = abspath(ARGS[3])
const ITASK = parse(Int, ARGS[4]); const NTASK = parse(Int, ARGS[5])
const ANN_AMIN = length(ARGS) >= 6 ? parse(Float64, ARGS[6]) : 0.03
cd(joinpath(WM_SRC, "Nlevels_Runs"))
@suppress include(joinpath(WM_SRC, "super_rad.jl"))
isdefined(Main, :gw_kerr_build_channel) || @suppress include(joinpath(WM_SRC, "Numerics", "gw_kerr_build.jl"))
mkpath(OUTDIR)
println("julia ", VERSION, " threads ", Threads.nthreads(), " task ", ITASK, "/", NTASK, " ann alpha_min ", ANN_AMIN); flush(stdout)
lines = filter(!isempty, readlines(LIST))
for (i, line) in enumerate(lines)
    (i - 1) % NTASK == ITASK - 1 || continue
    f = split(line)
    kind = Symbol(f[1]); v = parse.(Int, f[2:7])
    sa = (v[1], v[2], v[3]); sb = (v[4], v[5], v[6])
    path = joinpath(OUTDIR, gw_kerr_table_name(kind, sa, sb))
    t0 = time()
    try
        if kind == :ann
            gw_kerr_build_channel(kind, sa, sb; path=path, verbose=false, alpha_min=ANN_AMIN)
        else
            gw_kerr_build_channel(kind, sa, sb; path=path, verbose=false)
        end
        println("done ", line, " ", round(time() - t0, digits=1), " s"); flush(stdout)
    catch e
        println("error ", line, " ", sprint(showerror, e)[1:min(end, 200)]); flush(stdout)
    end
end
