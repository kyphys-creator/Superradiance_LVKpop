#!/bin/zsh
# E100: 解いていない点がなくなるまで、点を選ぶのと解くのをくり返す。 e100_boundary_all.sh <1 点の上限の秒>
cd ${0:A:h}
for k in {1..12}; do
  r=($(~/miniforge3/bin/python3 e100_boundary.py next))
  [[ $r[1] == 0 ]] && break
  echo "round $r[1]: $r[2] points $(date)"
  zsh e100_boundary.sh $r[1] $1
done
echo finished; date
