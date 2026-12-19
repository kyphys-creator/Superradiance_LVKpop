#!/bin/zsh
# E85: same nodes, modified integration with the tight limits (as in job 5135330); compare with e85_branch.sh (unmodified).
cd /Users/koichiromacstudio/Documents/Claude/Superradiance_LVKpop/research/calc
C=$PWD/../../Refs/code; D=$PWD/out/work/wm_branch
~/miniforge3/bin/python3 - <<'PY'
import os, wmtab
D = os.path.join("out", "work", "wm_branch")
for v in ("mod_tight",):
    for k in [(1, 42, 15, 18, 0), (1, 42, 15, 19, 0), (1, 42, 15, 20, 0), (1, 41, 4, 15, 0), (1, 41, 6, 14, 0)]:
        d = os.path.abspath(os.path.join(D, v)); os.makedirs(d, exist_ok=True)
        open(os.path.join(d, "jobs_%s.tsv" % wmtab.node_tag(k)), "w").write("\t".join(wmtab.node_args(k, os.path.join(d, wmtab.node_tag(k)))) + "\n")
PY
for j in $D/mod_tight/jobs_*.tsv; do
  env NL_AVG=1 NL_QSS=1 NL_AVG_TFAC=0.01 NL_QSS_TFAC=0.01 NL_AVG_DCHI=1e-4 NL_T_REBASE=1 NL_MAX_WALL_SEC=14400 WM_SRC_DIR=$C/wm_qss/src NL_GW_KERR_DIR=$C/gw_kerr_n9 OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1 julia --project=$C/wm_env e36_wm_batch.jl $j > ${j%.tsv}.log 2>&1 &
done
wait; date
