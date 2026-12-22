#!/bin/bash
# per group: R C S MB DM H D F I8 NBUF LAT THR WSRC
source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
CFGS=(
 "4 4 2 2 16 2 8 32 1 3 4 1 1"
 "4 4 4 2 32 2 16 32 0 4 5 3 0"
 "8 4 2 1 16 1 8 8 1 2 4 1 1"
 "4 8 4 4 32 2 16 64 0 3 4 2 0"
)
for c in "${CFGS[@]}"; do
  set -- $c
  rm -rf sim_build_lc results.xml
  LC_R=$1 LC_C=$2 LC_S=$3 LC_MB=$4 LC_DM=$5 LC_H=$6 LC_D=$7 LC_F=$8 LC_I8=$9 LC_NBUF=${10} LC_LAT=${11} LC_THR=${12} LC_WSRC=${13} \
    make -f Makefile.lc > lc.log 2>&1
  if grep -q "LC R=" lc.log; then grep -E "LC R=|\[intermediate\]|FAIL" lc.log | cut -c1-260 | head -8; else echo "config [$c] has no result line:"; grep -E "intermediate|ERROR|Error|error" lc.log | cut -c1-260 | head -12; tail -8 lc.log; fi
done
