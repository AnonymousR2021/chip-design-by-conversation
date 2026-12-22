#!/bin/bash
# decode step 3: dec_core runs a full decode layer for several consecutive tokens. Per group: C HG LAT THR SEED NOISE DM H D F QKN T0 NTOK WSRC
cd "$(dirname "$0")"; source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
python3 gen_rsqrt_lut.py > /dev/null
[ -f dexp_lut.hex ] || python3 -c "
from gen_exp_lut import exp_lut
open('dexp_lut.hex', 'w').write(''.join('%08x\n' % int(v) for v in exp_lut()))"
for c in "4 2 4 1 1 0.0 32 4 8 48 1 5 3 -1" "4 1 4 1 2 0.5 32 2 8 32 0 0 3 -1" "8 2 8 1 3 0.7 64 4 16 64 1 9 3 -1" \
         "4 4 6 2 4 0.5 32 8 8 48 1 30 2 -1" "8 4 5 3 5 0.9 32 8 16 32 0 3 3 -1" "8 2 20 1 6 0.0 256 8 32 512 1 64 2 0"; do
  set -- $c
  rm -rf sim_build_dc results.xml
  DC_C=$1 DC_HG=$2 DC_LAT=$3 DC_THR=$4 DC_SEED=$5 DC_NOISE=$6 DC_DM=$7 DC_H=$8 DC_D=$9 DC_F=${10} DC_QKN=${11} DC_T0=${12} DC_NTOK=${13} DC_WSRC=${14} \
    make -f Makefile.dc > dc.log 2>&1
  if grep -aq "DC C=" dc.log; then grep -a -E "DC C=|TESTS=|MEM_SYS_ERROR|ERROR" dc.log | cut -c1-600
  else echo "config [$c] has no result line:"; grep -a -E "AssertionError|MEM_SYS_ERROR|ERROR|rror" dc.log | cut -c1-300 | head -8; tail -5 dc.log; fi
done
