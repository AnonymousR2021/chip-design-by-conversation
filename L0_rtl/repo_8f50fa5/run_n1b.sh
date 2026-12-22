#!/bin/bash
# N1b new-feature tests: attention block with 14-bit softmax probabilities (two 7-bit planes), compared bit by bit with the integer reference. Per group: R C S MB D N NV NBUF LAT THR WSRC [mask]
source ~/chip/venv/bin/activate 2>/dev/null
export PYTHONPATH=$PWD:$PYTHONPATH
CFGS=(
 "4 4 4 2 16 24 20 4 5 3 0"
 "4 8 4 1 32 32 32 3 4 2 0"
 "4 8 8 2 32 64 50 3 4 1 1"
 "8 8 4 1 16 32 32 2 4 1 1"
 "4 4 4 2 16 32 32 3 4 1 1 CAUSAL"
)
echo "== attention block attn_block: 14-bit softmax"
for c in "${CFGS[@]}"; do
  set -- $c
  rm -rf sim_build_blk results.xml
  X=""; [ "${12}" = CAUSAL ] && X="BK_CAUSAL=1"
  env $X BK_P14=1 BK_R=$1 BK_C=$2 BK_S=$3 BK_MB=$4 BK_D=$5 BK_N=$6 BK_NV=$7 BK_NBUF=$8 BK_LAT=$9 BK_THR=${10} BK_WSRC=${11} \
    make -f Makefile.blk > blk.log 2>&1
  if grep -q "BLK R=" blk.log; then grep -E "BLK R=|FAIL=[1-9]|got |want " blk.log | cut -c1-260 | head -6; else echo "config [$c] has no result line:"; grep -aE "rror|ssert" blk.log | head -6; tail -5 blk.log; fi
done
echo "== full layer layer_core: 14-bit softmax + N1a (per-channel shift + 16-bit activation table). Per group: R C S MB DM H D F I8 NBUF LAT THR WSRC W4P"
for c in "4 4 4 2 32 2 16 32 0 4 5 3 0 0" "4 8 4 4 32 2 16 64 0 3 4 2 0 1" "4 8 8 4 32 2 16 64 1 3 4 1 1 0"; do
  set -- $c
  rm -rf sim_build_lc results.xml
  LC_P14=1 LC_N1A=1 LC_R=$1 LC_C=$2 LC_S=$3 LC_MB=$4 LC_DM=$5 LC_H=$6 LC_D=$7 LC_F=$8 LC_I8=$9 LC_NBUF=${10} LC_LAT=${11} LC_THR=${12} LC_WSRC=${13} LC_W4P=${14} \
    make -f Makefile.lc > lc_n1b.log 2>&1
  if grep -q "LC R=" lc_n1b.log; then grep -E "LC R=|FAIL=[1-9]" lc_n1b.log | cut -c1-300 | head -4; else echo "config [$c] has no result line:"; grep -E "intermediate|ERROR|Error|error" lc_n1b.log | cut -c1-260 | head -12; tail -8 lc_n1b.log; fi
done
