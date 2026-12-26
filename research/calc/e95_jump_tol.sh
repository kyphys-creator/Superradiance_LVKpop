#!/bin/zsh
# E95: the two points on either side of the jump of E94, with the solver tolerance scaled by 1, 0.1 and 0.01 (unmodified time integration).
cd ${0:A:h}
C=$PWD/../../Refs/code; D=$PWD/out/work/e95_jump_tol
~/miniforge3/bin/python3 - <<'PY'
import os
import e85_offnode as E85
import e94_jump_probe as E94
D = os.path.abspath(os.path.join("out", "work", "e95_jump_tol")); os.makedirs(D, exist_ok=True)
for side, lf in (("lo", 15.65725), ("hi", 15.6575)):
    for tol in ("1", "0.1", "0.01"):
        tag = "%s_t%s" % (side, tol)
        open(os.path.join(D, tag + ".tsv"), "w").write("\t".join(E85.args_of(E94.M, E94.CHI0, E94.ALPHA, 10.0 ** lf, os.path.join(D, tag))) + "\n")
PY
for j in $D/*.tsv; do v=${${j:t}%.tsv}; s=${v#*_t}
  env NL_RELTOL_SCALE=$s NL_MAX_WALL_SEC=${1:-3600} WM_SRC_DIR=$C/wm_qss/src NL_GW_KERR_DIR=$C/gw_kerr_n9 OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1 julia --project=$C/wm_env e36_wm_batch.jl $j > ${j%.tsv}.log 2>&1 &
done
wait; date; tail -q -n 1 $D/*.log | cut -c1-60
