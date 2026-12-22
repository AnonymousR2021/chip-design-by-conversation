#!/bin/bash
# N1b-2 new-feature tests (decode path): decode_attn 14-bit probabilities 5 groups + dec_core full-layer decode (per-channel shift + 16-bit activation table + 14-bit probabilities) 4 groups, compared bit by bit
cd "$(dirname "$0")"; source ~/chip/venv/bin/activate 2>/dev/null
export PYTHONPATH=$PWD:$PYTHONPATH
python3 gen_rsqrt_lut.py > /dev/null
python3 -c "
from gen_exp_lut import exp_lut
open('dexp_lut.hex', 'w').write(''.join('%08x\n' % int(v) for v in exp_lut()))"
echo "== decode_attn 14-bit probabilities. Per group: DL HG SEED IDLE"
for c in "4 1 1 0.0" "4 2 2 0.3" "8 2 3 0.3" "8 4 4 0.5" "4 4 5 0.3"; do
  set -- $c
  rm -rf sim_build_da results.xml
  DA_P14=1 DA_DL=$1 DA_HG=$2 DA_SEED=$3 DA_IDLE=$4 DA_NCFG=10 make -f Makefile.da > da_n1b2.log 2>&1
  if grep -aq "DA DL=" da_n1b2.log; then grep -a -E "DA DL=|ERROR" da_n1b2.log | cut -c1-200 | head -3
  else echo "config [$c] has no result line:"; grep -a -E "ERROR|Error|error|assert" da_n1b2.log | cut -c1-200 | head -8; tail -5 da_n1b2.log; fi
done
echo "== dec_core full-layer decode (all three N1 features on). Per group: C HG LAT THR SEED NOISE DM H D F QKN T0 NTOK WSRC"
for c in "4 2 4 1 1 0.0 32 4 8 48 1 5 3 -1" "4 1 4 1 2 0.5 32 2 8 32 0 0 3 -1" "8 2 8 1 3 0.7 64 4 16 64 1 9 3 -1" "8 4 5 3 5 0.9 32 8 16 32 0 3 3 -1"; do
  set -- $c
  rm -rf sim_build_dc results.xml
  DC_N1=1 DC_C=$1 DC_HG=$2 DC_LAT=$3 DC_THR=$4 DC_SEED=$5 DC_NOISE=$6 DC_DM=$7 DC_H=$8 DC_D=$9 DC_F=${10} DC_QKN=${11} DC_T0=${12} DC_NTOK=${13} DC_WSRC=${14} \
    make -f Makefile.dc > dc_n1b2.log 2>&1
  if grep -aq "DC C=" dc_n1b2.log; then grep -a -E "DC C=|MEM_SYS_ERROR|ERROR" dc_n1b2.log | cut -c1-260
  else echo "config [$c] has no result line:"; grep -a -E "AssertionError|MEM_SYS_ERROR|ERROR|rror" dc_n1b2.log | cut -c1-300 | head -8; tail -5 dc_n1b2.log; fi
done
