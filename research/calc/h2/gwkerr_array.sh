#!/bin/bash
# 重力波の Teukolsky の表づくりのジョブ配列の 1 本(gwkerr_submit.sh から sbatch で投げる)。 gwkerr_array.sh <場所> <一覧> <本数> <消滅の alpha の下限>
# 場所($SCRATCH/srlvk/<名前>)に gwkerr_task.jl と一覧を置いておく。表は 場所/tables、記録は 場所/log。1 本は 1 コア。
set -u
dir=$1; list=$2; ntask=$3; amin=$4
if ! type module >/dev/null 2>&1; then . /etc/profile.d/modules.sh 2>/dev/null || true; fi
module purge >/dev/null 2>&1
module load julia/1.11.1
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
echo "=== gwkerr $SLURM_ARRAY_TASK_ID/$ntask job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} on $(hostname) ($(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs)) start $(date '+%F %T')"
julia --project="$HOME/wm/env" "$dir/gwkerr_task.jl" "$HOME/wm/Axion_SR/src" "$dir/tables" "$dir/$list" "$SLURM_ARRAY_TASK_ID" "$ntask" "$amin"
rc=$?
echo "=== peak memory (cgroup): $(cat /sys/fs/cgroup/$(cut -d: -f3 /proc/self/cgroup | head -1)/memory.peak 2>/dev/null || echo unknown)"
echo "=== end $(date '+%F %T') exit $rc"
exit $rc
