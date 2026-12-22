#!/bin/bash
# N1a: nq_top per-channel shift. Per group: R C S MB Dm Nout NBUF LAT THR WSRC I8 CHSH
source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
for c in "4 4 2 2 16 8 3 4 1 1 1 1" "4 4 4 2 32 12 4 5 3 0 1 1" "8 4 2 1 24 8 2 4 1 1 0 1" "4 8 4 1 32 16 3 4 2 0 1 1"; do
  set -- $c
  rm -rf sim_build_nq results.xml
  NQ_R=$1 NQ_C=$2 NQ_S=$3 NQ_MB=$4 NQ_DM=$5 NQ_NOUT=$6 NQ_NBUF=$7 NQ_LAT=$8 NQ_THR=$9 NQ_WSRC=${10} NQ_I8=${11} NQ_CHSH=${12} \
    make -f Makefile.nq > nq_n1a.log 2>&1
  if grep -q "NQ R=" nq_n1a.log; then grep -E "NQ R=|FAIL=[1-9]|got |want " nq_n1a.log | cut -c1-260 | head -4; else echo "config [$c] has no result line:"; tail -15 nq_n1a.log; fi
done
