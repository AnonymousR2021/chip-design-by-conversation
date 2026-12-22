#!/bin/bash
source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
python3 gen_rsqrt_lut.py
for l in 1 2 4 8; do
  rm -rf sim_build_rn results.xml
  RN_L=$l make -f Makefile.rn > rn_$l.log 2>&1
  if grep -q "RMSNORM" rn_$l.log; then grep -E "RMSNORM|FAIL" rn_$l.log; else echo "L=$l has no result line, last output:"; tail -25 rn_$l.log; fi
done
