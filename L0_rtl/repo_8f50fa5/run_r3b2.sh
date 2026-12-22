#!/bin/bash
# R3b-2: fused softmax first pass (BK_AFZ=1). Per group: R C S MB D N NV NBUF LAT THR WSRC CAUSAL NPRE QOFF MLO MHI P14
source ~/chip/venv/bin/activate 2>/dev/null
export PYTHONPATH=$PWD:$PYTHONPATH
for c in "4 4 2 2 16 16 16 3 4 1 1 0 0 0 0 0 0" "4 4 2 2 16 16 16 3 4 1 1 1 0 0 0 0 0" "4 4 2 2 16 16 16 3 4 1 1 1 5 0 0 0 0" "4 4 2 2 16 16 16 3 4 1 1 1 0 6 0 0 0" \
         "4 4 4 2 16 24 20 4 5 3 0 0 0 0 3 7 0" "8 4 2 1 16 16 13 2 4 1 1 1 4 2 5 8 0" "4 8 4 1 32 32 32 3 4 2 0 1 9 12 13 16 0" \
         "4 4 4 2 16 24 20 4 5 3 0 0 0 0 0 0 1" "4 8 8 2 32 64 50 3 4 1 1 0 0 0 0 0 1" "8 8 4 1 16 32 32 2 4 1 1 0 0 0 0 0 1" "4 4 4 2 16 32 32 3 4 1 1 1 0 0 0 0 1" "4 8 4 4 32 80 70 3 4 1 1 1 30 0 0 0 0"; do
  set -- $c
  rm -rf sim_build_blk results.xml
  BK_AFZ=1 BK_P14=${17} BK_R=$1 BK_C=$2 BK_S=$3 BK_MB=$4 BK_D=$5 BK_N=$6 BK_NV=$7 BK_NBUF=$8 BK_LAT=$9 BK_THR=${10} BK_WSRC=${11} BK_CAUSAL=${12} BK_NPRE=${13} BK_QOFF=${14} BK_MLO=${15} BK_MHI=${16} \
    make -f Makefile.blk > blk_r3b2.log 2>&1
  if grep -aq "BLK R=" blk_r3b2.log && ! grep -aq "_ERROR" blk_r3b2.log; then grep -aE "BLK R=|FAIL=[1-9]" blk_r3b2.log | cut -c1-260 | head -3
  else echo "config [$c] has no result line or _ERROR:"; grep -aE "_ERROR|Error|error|ssert" blk_r3b2.log | grep -v "rror messages" | head -5; fi
done
