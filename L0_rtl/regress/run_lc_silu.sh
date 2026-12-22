#!/bin/bash
# same 4 configs as run_lc.sh, MLP gate switched to SiLU (host writes the activation table)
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
  LC_SILU=1 LC_R=$1 LC_C=$2 LC_S=$3 LC_MB=$4 LC_DM=$5 LC_H=$6 LC_D=$7 LC_F=$8 LC_I8=$9 LC_NBUF=${10} LC_LAT=${11} LC_THR=${12} LC_WSRC=${13} \
    make -f Makefile.lc > lc_silu.log 2>&1
  if grep -aq "LC R=" lc_silu.log; then grep -a -E "LC R=|\[intermediate\] MLP|FAIL" lc_silu.log | cut -c1-170 | head -3
  else echo "config [$c] has no result line:"; grep -a -E "intermediate|ERROR|Error|error" lc_silu.log | cut -c1-170 | head -8; tail -5 lc_silu.log; fi
done
