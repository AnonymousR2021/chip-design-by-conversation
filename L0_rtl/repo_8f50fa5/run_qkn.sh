#!/bin/bash
source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
python3 gen_rsqrt_lut.py > /dev/null
export EXTRA_V="$(grep -lE "^[[:space:]]*module[[:space:]]+(rope|rowquant)[[:space:]]*[#(]" $PWD/*.v | sort -u | tr "\n" " ")"
echo "rope/rowquant source files: $EXTRA_V"
for c in "4 4 2 4 1" "4 4 2 8 2" "2 2 4 8 3" "4 8 2 4 4" "4 4 2 32 5"; do
  set -- $c
  rm -rf sim_build_qkn results.xml
  QK_R=$1 QK_C=$2 QK_S=$3 QK_DB=$4 QK_SEED=$5 make -f Makefile.qkn > qkn.log 2>&1
  if grep -aq "QKNORM" qkn.log; then grep -a -E "QKNORM|FAIL" qkn.log | cut -c1-260
  else echo "R=$1 C=$2 S=$3 DB=$4 has no result line:"; grep -a -E "AssertionError|ERROR|Error|error" qkn.log | cut -c1-260 | head -8; tail -6 qkn.log; fi
done
