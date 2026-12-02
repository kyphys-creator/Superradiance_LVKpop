#!/bin/bash
# 重力波の Teukolsky の表づくり: 1 本のジョブに NW 表ぶんを並べて流す(gwkerr_packsubmit.sh から sbatch で投げる)。
#   gwkerr_pack.sh <場所> <一覧> <本数> <1 本に並べる数 NW> <消滅の alpha の下限>
# 一覧の行を (本数 x NW) 個の受け持ちに分け、この本は自分の NW 個を、NW 個の julia(1 個 1 コア)で同時に作る。
# 表は 場所/tables、記録は 場所/log。SIGTERM(時間の上限・scancel)は子に渡す(できた行は表に残り、流し直すと続きから作る)。
set -u
dir=$1; list=$2; ntask=$3; nw=$4; amin=$5
if ! type module >/dev/null 2>&1; then . /etc/profile.d/modules.sh 2>/dev/null || true; fi
module purge >/dev/null 2>&1
module load julia/1.11.1
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
t=$SLURM_ARRAY_TASK_ID
echo "=== gwkerr pack $t/$ntask x $nw job ${SLURM_ARRAY_JOB_ID}_${t} on $(hostname) ($(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs), $(nproc) cpus) start $(date '+%F %T')"
pids=()
for k in $(seq 1 "$nw"); do
    i=$(( (t - 1) * nw + k ))
    julia --project="$HOME/wm/env" "$dir/gwkerr_task.jl" "$HOME/wm/Axion_SR/src" "$dir/tables" "$dir/$list" "$i" "$(( ntask * nw ))" "$amin" > "$dir/log/w_${t}_${k}.out" 2>&1 &
    pids+=($!)
done
trap 'echo "=== SIGTERM $(date "+%F %T")"; kill -TERM "${pids[@]}" 2>/dev/null' TERM
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=$?; done
echo "=== peak memory (cgroup): $(cat /sys/fs/cgroup/$(cut -d: -f3 /proc/self/cgroup | head -1)/memory.peak 2>/dev/null || echo unknown)"
grep -h "^done\|^error" "$dir"/log/w_${t}_*.out
echo "=== end $(date '+%F %T') exit $rc"
exit $rc
