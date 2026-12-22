#!/bin/bash
# R2: INT4 QKV / O projection weights. nq alone 4 groups (NQ_I8=0); full layer layer_core (test_lc) and layer_seq (test_ls) 3 groups each (LC_W4P=1)
source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
for c in "4 4 2 2 16 8 3 4 1 1" "4 4 4 2 32 12 4 5 3 0" "8 4 2 1 24 8 2 4 1 1" "4 8 4 1 32 16 3 4 2 0"; do
  set -- $c; rm -rf sim_build_nq results.xml
  NQ_R=$1 NQ_C=$2 NQ_S=$3 NQ_MB=$4 NQ_DM=$5 NQ_NOUT=$6 NQ_NBUF=$7 NQ_LAT=$8 NQ_THR=$9 NQ_WSRC=${10} NQ_I8=0 make -f Makefile.nq > nq_r2.log 2>&1
  if grep -aq "NQ R=" nq_r2.log; then echo "nq INT4 [$c] $(grep -aoE 'FAIL=[0-9]' nq_r2.log | head -1) $(grep -aoE 'bit-identical' nq_r2.log | head -1)"; else echo "nq INT4 [$c] has no result line"; grep -aE "Error|ssert" nq_r2.log | head -3; fi
done
for t in lc ls; do
  for c in "4 4 2 2 16 2 8 32 1 3 4 1 1" "4 4 4 2 32 2 16 32 0 4 5 3 0" "4 8 4 4 32 2 16 64 0 3 4 2 0"; do
    set -- $c; rm -rf sim_build_$t results.xml
    LC_R=$1 LC_C=$2 LC_S=$3 LC_MB=$4 LC_DM=$5 LC_H=$6 LC_D=$7 LC_F=$8 LC_I8=$9 LC_NBUF=${10} LC_LAT=${11} LC_THR=${12} LC_WSRC=${13} LC_W4P=1 \
      make -f Makefile.$t > ${t}_r2.log 2>&1
    if grep -aq "LC R=" ${t}_r2.log; then echo "$t w4p [$c] $(grep -aoE 'FAIL=[0-9]' ${t}_r2.log | head -1) $(grep -aoE 'bit-identical|all identical|identical' ${t}_r2.log | head -1)"; else echo "$t w4p [$c] has no result line"; grep -aE "intermediate|Error|ssert" ${t}_r2.log | cut -c1-200 | head -4; fi
  done
done
