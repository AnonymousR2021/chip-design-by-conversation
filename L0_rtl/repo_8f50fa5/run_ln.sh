#!/bin/bash
source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
python3 gen_rsqrt_lut.py > /dev/null
for c in "1 1" "2 2" "4 3" "8 4"; do
  set -- $c
  rm -rf sim_build_ln results.xml
  RN_L=$1 RN_SEED=$2 RN_ROWS=80 make -f Makefile.ln > ln.log 2>&1
  if grep -aq "LAYERNORM" ln.log; then grep -a -E "LAYERNORM|FAIL" ln.log | cut -c1-200
  else echo "L=$1 has no result line:"; grep -a -E "AssertionError|ERROR|Error|error" ln.log | cut -c1-200 | head -8; tail -6 ln.log; fi
done
