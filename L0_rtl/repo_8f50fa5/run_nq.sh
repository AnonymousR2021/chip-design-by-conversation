#!/bin/bash
# per group: R C S MB Dm Nout NBUF LAT THR WSRC
source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
CFGS=(
 "4 4 2 2 16 8 3 4 1 1"
 "4 4 4 2 32 12 4 5 3 0"
 "8 4 2 1 24 8 2 4 1 1"
 "4 8 4 1 32 16 3 4 2 0"
)
for c in "${CFGS[@]}"; do
  set -- $c
  rm -rf sim_build_nq results.xml
  NQ_R=$1 NQ_C=$2 NQ_S=$3 NQ_MB=$4 NQ_DM=$5 NQ_NOUT=$6 NQ_NBUF=$7 NQ_LAT=$8 NQ_THR=$9 NQ_WSRC=${10} \
    make -f Makefile.nq > nq.log 2>&1
  if grep -q "NQ R=" nq.log; then grep -E "NQ R=|FAIL|got |want " nq.log | head -8; else echo "config [$c] has no result line, last output:"; tail -25 nq.log; fi
done
