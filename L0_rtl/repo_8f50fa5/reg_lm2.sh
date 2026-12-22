#!/bin/bash
source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
./run_lm.sh 2>&1 | cut -c1-200 | grep -a -E "LC R=|no result line|FAIL|Error"
echo "--- NL=3 ---"
rm -rf sim_build_lm results.xml
LM_NL=3 LC_R=4 LC_C=4 LC_S=2 LC_MB=2 LC_DM=16 LC_H=2 LC_D=8 LC_F=32 LC_I8=1 LC_NBUF=3 LC_LAT=4 LC_THR=1 LC_WSRC=1 make -f Makefile.lm > lm_nl3.log 2>&1
grep -a -E "LC R=|feedback\]|PASS|FAIL" lm_nl3.log | cut -c1-200 | head
