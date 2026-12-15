#!/bin/zsh
# E84: which jump limit matters. Two nodes with a known answer (E83: the unmodified solver finished them).
# Each run tightens one limit by a factor 10 and keeps the other production settings.
cd /Users/koichiromacstudio/Documents/Claude/Superradiance_LVKpop/research/calc
C=$PWD/../../Refs/code; D=$PWD/out/work/wm_knobs
~/miniforge3/bin/python3 - <<'PY'
import os, wmtab
D = os.path.join("out", "work", "wm_knobs")
for v in ("avg_tfac", "qss_tfac", "avg_dchi"):
    for k in [(1, 36, 0, 20, 0), (1, 36, 4, 19, 0)]:
        d = os.path.abspath(os.path.join(D, v)); os.makedirs(d, exist_ok=True)
        open(os.path.join(d, "jobs_%s.tsv" % wmtab.node_tag(k)), "w").write("\t".join(wmtab.node_args(k, os.path.join(d, wmtab.node_tag(k)))) + "\n")
PY
run() { v=$1; shift
  for j in $D/$v/jobs_*.tsv; do
    env NL_MAX_WALL_SEC=21600 WM_SRC_DIR=$C/wm_qss/src NL_GW_KERR_DIR=$C/gw_kerr_n9 OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1 NL_AVG=1 NL_QSS=1 NL_T_REBASE=1 "$@" julia --project=$C/wm_env e36_wm_batch.jl $j > ${j%.tsv}.log 2>&1 &
  done }
run avg_tfac NL_AVG_TFAC=0.01
run qss_tfac NL_AVG_TFAC=0.1 NL_QSS_TFAC=0.01
run avg_dchi NL_AVG_TFAC=0.1 NL_AVG_DCHI=1e-4
wait; date; cat $D/*/*/done.txt
