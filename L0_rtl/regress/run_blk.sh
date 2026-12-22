#!/bin/bash
# per group: R C S MB D N NV NBUF LAT THR WSRC
source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
CFGS=(
 "4 4 2 2 16 16 16 3 4 1 1"
 "4 4 4 2 16 24 20 4 5 3 0"
 "8 4 2 1 16 16 9 2 4 1 1"
 "4 8 4 1 32 32 32 3 4 2 0"
)
for c in "${CFGS[@]}"; do
  set -- $c
  rm -rf sim_build_blk results.xml
  BK_R=$1 BK_C=$2 BK_S=$3 BK_MB=$4 BK_D=$5 BK_N=$6 BK_NV=$7 BK_NBUF=$8 BK_LAT=$9 BK_THR=${10} BK_WSRC=${11} \
    make -f Makefile.blk > blk.log 2>&1
  if grep -q "BLK R=" blk.log; then grep -E "BLK R=|FAIL|got |want " blk.log | head -8; else echo "config [$c] has no result line, last output:"; tail -25 blk.log; fi
done
