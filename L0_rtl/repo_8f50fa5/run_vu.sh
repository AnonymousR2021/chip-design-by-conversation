#!/bin/bash
# decode step 2: vector unit. Per group: L SEED
cd "$(dirname "$0")"; source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
python3 gen_rsqrt_lut.py > /dev/null
for c in "1 1" "2 2" "4 3" "4 4" "8 5"; do
  set -- $c
  rm -rf sim_build_vu results.xml
  VU_L=$1 VU_SEED=$2 VU_NOPS=40 make -f Makefile.vu > vu.log 2>&1
  if grep -aq "VU L=" vu.log; then grep -a -E "VU L=|TESTS=|ERROR" vu.log | cut -c1-400
  else echo "config [$c] has no result line:"; grep -a -E "AssertionError|ERROR|rror" vu.log | cut -c1-260 | head -8; tail -5 vu.log; fi
done
