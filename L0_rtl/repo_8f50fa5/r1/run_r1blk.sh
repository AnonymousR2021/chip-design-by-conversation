#!/bin/bash
# R1: general attention mask. Per group: R C S MB D N NV NBUF LAT THR WSRC CAUSAL NPRE QOFF MLO MHI
source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
for c in "4 4 2 2 16 16 16 3 4 1 1 1 0 0 0 0" "4 4 2 2 16 16 16 3 4 1 1 1 5 0 0 0" "4 4 2 2 16 16 16 3 4 1 1 1 0 6 0 0" \
         "4 4 4 2 16 24 20 4 5 3 0 0 0 0 3 7" "8 4 2 1 16 16 13 2 4 1 1 1 4 2 5 8" "4 8 4 1 32 32 32 3 4 2 0 1 9 12 13 16"; do
  set -- $c
  rm -rf sim_build_blk results.xml
  BK_R=$1 BK_C=$2 BK_S=$3 BK_MB=$4 BK_D=$5 BK_N=$6 BK_NV=$7 BK_NBUF=$8 BK_LAT=$9 BK_THR=${10} BK_WSRC=${11} BK_CAUSAL=${12} BK_NPRE=${13} BK_QOFF=${14} BK_MLO=${15} BK_MHI=${16} \
    make -f Makefile.blk > blk_r1.log 2>&1
  if grep -aq "BLK R=" blk_r1.log; then echo "[causal=${12} npre=${13} qoff=${14} mask=[${15},${16})] $(grep -aoE 'FAIL=[0-9]' blk_r1.log | head -1) $(grep -aE 'BLK R=' blk_r1.log | grep -oE 'bit-identical|not identical' | head -1)"; else echo "config [$c] has no result line:"; grep -aE "Error|error|ssert" blk_r1.log | head -5; fi
done
