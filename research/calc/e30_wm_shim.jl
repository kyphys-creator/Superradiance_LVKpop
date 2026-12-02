# E30: Witte & Mummery の公開コード(Refs/code/Axion_SR、コミット 5c1ffaf)の run_Nlevels.jl を、手を加えずに動かすための包み。
# 公開コードは OrdinaryDiffEq.LinearSolve という名前を使う(solve_system_unified.jl の RadauIIA5 の linsolve)。
# いま入る OrdinaryDiffEq 6.111 にはその名前がないので、同じ LinearSolve のモジュールをその名前で見えるようにするだけ。
# 物理も解き方も変えない。引数はそのまま run_Nlevels.jl に渡る。
# 使い方(research/calc/e30_wm_run.sh から):
#   julia --project=Refs/code/wm_env research/calc/e30_wm_shim.jl --MassBH 10 --SpinBH 0.9 --f_a 1e14 --alpha 0.1 --Nmax 5 --tau_max 1e8 --outdir <dir> ...
using OrdinaryDiffEq
import LinearSolve
if !isdefined(OrdinaryDiffEq, :LinearSolve)
    @eval OrdinaryDiffEq const LinearSolve = $LinearSolve
end
# 環境変数 WM_SRC_DIR で、公開コードの src の場所を替えられる(E31 の切り分けで、1 行だけ変えた写し Refs/code/wm_noturnoff/src を使う)。
const WM_SRC = joinpath(get(ENV, "WM_SRC_DIR", joinpath(@__DIR__, "..", "..", "Refs", "code", "Axion_SR", "src")), "Nlevels_Runs")
cd(WM_SRC)
include(joinpath(WM_SRC, "run_Nlevels.jl"))
