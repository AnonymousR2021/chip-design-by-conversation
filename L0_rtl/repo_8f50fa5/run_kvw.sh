#!/bin/bash
# step 4: kv_wr writes the KV cache, decode_attn reads it back in a closed loop. Per group: C S HG LAT THR SEED NOISE
cd "$(dirname "$0")"; source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
[ -f dexp_lut.hex ] || python3 -c "
from gen_exp_lut import exp_lut
open('dexp_lut.hex', 'w').write(''.join('%08x\n' % int(v) for v in exp_lut()))"
for c in "4 2 2 4 1 1 0.0" "4 2 1 4 1 2 0.5" "8 2 2 8 1 3 0.7" "4 4 4 6 2 4 0.5" "4 1 2 4 1 5 0.3" "8 4 2 5 3 6 0.9"; do
  set -- $c
  rm -rf sim_build_kvw results.xml
  DM_C=$1 DM_S=$2 DM_HG=$3 DM_LAT=$4 DM_THR=$5 DM_SEED=$6 DM_NOISE=$7 DM_NCFG=8 make -f Makefile.kvw > kvw.log 2>&1
  if grep -aq "KVW C=" kvw.log; then grep -a -E "KVW C=|TESTS=|MEM_SYS_ERROR|ERROR" kvw.log | cut -c1-240
  else echo "config [$c] has no result line:"; grep -a -E "AssertionError|MEM_SYS_ERROR|ERROR|rror" kvw.log | cut -c1-240 | head -8; tail -5 kvw.log; fi
done
