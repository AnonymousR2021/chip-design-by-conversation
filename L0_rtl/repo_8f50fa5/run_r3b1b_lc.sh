#!/bin/bash
# R3b-1b: full layer layer_core with MLP fused H + wide quantization (LC_VM=3). Per group: R C S MB DM H D F I8 NBUF LAT THR WSRC W4P FBN VW [extra]
source ~/chip/venv/bin/activate 2>/dev/null
export PYTHONPATH=$PWD:$PYTHONPATH
for c in "4 4 2 2 16 2 8 32 1 3 4 1 1 0 0 4" "4 4 2 2 16 2 8 32 1 3 4 1 1 0 0 1" "8 4 2 1 16 1 8 32 1 2 4 1 1 0 4 4" "4 4 4 2 32 2 16 32 0 4 5 3 0 0 0 4" "4 8 4 4 32 2 16 128 0 3 4 2 0 1 8 4 LC_N1A=1" "4 8 8 4 32 2 16 64 1 3 4 1 1 0 4 4 LC_N1A=1 LC_P14=1"; do
  set -- $c
  rm -rf sim_build_lc results.xml
  env LC_VM=3 ${17} ${18} LC_VW=${16} LC_FBN=${15} LC_R=$1 LC_C=$2 LC_S=$3 LC_MB=$4 LC_DM=$5 LC_H=$6 LC_D=$7 LC_F=$8 LC_I8=$9 LC_NBUF=${10} LC_LAT=${11} LC_THR=${12} LC_WSRC=${13} LC_W4P=${14} \
    make -f Makefile.lc > lc_r3b1b.log 2>&1
  if grep -aq "LC R=" lc_r3b1b.log && ! grep -aq "_ERROR" lc_r3b1b.log; then grep -aE "LC R=|FAIL=[1-9]" lc_r3b1b.log | cut -c1-280 | head -3
  else echo "config [$c] has no result line or has _ERROR:"; grep -aE "_ERROR|intermediate|rror|ssert" lc_r3b1b.log | grep -v "rror messages" | cut -c1-260 | head -8; fi
done
