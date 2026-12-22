#!/bin/bash
# step 3: gemv reads GEMM-layout weights from mem_sys. Per group: C S LAT THR SEED NOISE
cd "$(dirname "$0")"; source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
for c in "4 2 4 1 1 0.0" "4 2 4 1 2 0.5" "4 4 6 2 3 0.5" "8 2 8 1 4 0.8" "4 1 4 1 5 0.3" "8 4 5 3 6 0.9"; do
  set -- $c
  rm -rf sim_build_gvm results.xml
  GM_C=$1 GM_S=$2 GM_LAT=$3 GM_THR=$4 GM_SEED=$5 GM_NOISE=$6 GM_NCFG=12 make -f Makefile.gvm > gvm.log 2>&1
  if grep -aq "GVM C=" gvm.log; then grep -a -E "GVM C=|TESTS=|MEM_SYS_ERROR|ERROR" gvm.log | cut -c1-240
  else echo "config [$c] has no result line:"; grep -a -E "AssertionError|MEM_SYS_ERROR|ERROR|rror" gvm.log | cut -c1-240 | head -8; tail -5 gvm.log; fi
done
