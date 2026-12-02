# E36: Witte & Mummery の公開コード(Refs/code/Axion_SR)の run_Nlevels.jl を、1 回の起動で多くの点について続けて動かす包み。
# 1 点ごとに julia を起動すると、起動とコンパイルに 20 秒ほどかかる(準位を絞った解は、計算そのものは 1 秒未満)。
# 公開コードのコードは写さない: 実行のときに run_Nlevels.jl を読み、先頭の super_rad.jl の読み込みの行だけを飛ばして、点ごとに
# そのまま評価する(super_rad.jl は初めに一度だけ読む)。物理も解き方も変えない。引数は run_Nlevels.jl にそのまま渡る。
# 使い方:
#   julia --project=Refs/code/wm_env research/calc/e36_wm_batch.jl <ジョブの一覧>
# ジョブの一覧は 1 行に 1 点で、run_Nlevels.jl の引数をタブで区切ったもの(--outdir を含む)。出力の場所に done.txt がある点は飛ばす。
# 点ごとに、公開コードの標準出力を <outdir>/run.log に、終わり方と秒数を <outdir>/done.txt に書く。
# 計算の時間の上限は、環境変数 NL_MAX_WALL_SEC(公開コードの決まり。1 点ごと)。
using OrdinaryDiffEq
import LinearSolve
if !isdefined(OrdinaryDiffEq, :LinearSolve)      # e30_wm_shim.jl と同じ(公開コードが使う名前を見えるようにするだけ)
    @eval OrdinaryDiffEq const LinearSolve = $LinearSolve
end
using Random
using DelimitedFiles
using Suppressor
using ArgParse
using Dates

const WM_SRC = joinpath(get(ENV, "WM_SRC_DIR", joinpath(@__DIR__, "..", "..", "Refs", "code", "Axion_SR", "src")), "Nlevels_Runs")
const WM_SCRIPT = joinpath(WM_SRC, "run_Nlevels.jl")
const JOBFILE = abspath(ARGS[1])
cd(WM_SRC)
@suppress include(joinpath(WM_SRC, "..", "super_rad.jl"))
# run_Nlevels.jl の本文(super_rad.jl を読む行を除く)
const WM_BODY = join(filter(l -> !occursin("super_rad.jl", l) || !occursin("include", l), readlines(WM_SCRIPT)), "\n")

function run_jobs(jobfile)
    jobs = filter(!isempty, readlines(jobfile))
    for (i, line) in enumerate(jobs)
        args = String.(split(line, '\t'))
        k = findfirst(==("--outdir"), args)
        k === nothing && error("job $i: --outdir がない")
        outdir = args[k + 1]
        mkpath(outdir)
        donef = joinpath(outdir, "done.txt")
        if isfile(donef)
            println("job $i/$(length(jobs)) exists $outdir"); flush(stdout)
            continue
        end
        empty!(ARGS); append!(ARGS, args)
        t0 = time()
        status = "ok"
        open(joinpath(outdir, "run.log"), "w") do io
            redirect_stdio(stdout=io, stderr=io) do
                try
                    include_string(Main, WM_BODY, WM_SCRIPT)
                catch e
                    status = "error"
                    showerror(io, e, catch_backtrace())
                    println(io)
                end
            end
        end
        dt = time() - t0
        write(donef, "$status $(round(dt, digits=2))\n")
        println("job $i/$(length(jobs)) $status $(round(dt, digits=1)) s $outdir"); flush(stdout)
    end
end

run_jobs(JOBFILE)
