#!/bin/bash
# whole-chip T1c: npu_top runs the first three decode configs of test_ld through APB (host) + AXI4 (external DRAM); must be bit-identical. Per group: C HG LAT THR SEED DM H D F QKN T0 NTOK NL WSRC
cd "$(dirname "$0")"; source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
python3 mk_loop.py > /dev/null || exit 1
python3 gen_rsqrt_lut.py > /dev/null
for c in "4 2 4 1 1 32 4 8 48 1 5 3 2 -1" "4 1 4 1 2 32 2 8 32 0 0 3 3 -1" "8 2 8 1 3 64 4 16 64 1 9 2 2 -1"; do
  set -- $c
  rm -rf sim_build_top results.xml
  LD_C=$1 LD_HG=$2 LD_LAT=$3 LD_THR=$4 LD_SEED=$5 LD_DM=$6 LD_H=$7 LD_D=$8 LD_F=$9 LD_QKN=${10} LD_T0=${11} LD_NTOK=${12} LD_NL=${13} LD_WSRC=${14} \
    make -f Makefile.top > top.log 2>&1
  if grep -aq "TOP C=" top.log; then grep -a -E "TOP C=|\[APB\]|TESTS=|MEM_SYS_ERROR|AXI_ERROR|ERROR" top.log | cut -c1-600
  else echo "config [$c] has no result line:"; grep -a -E "AssertionError|MEM_SYS_ERROR|AXI_ERROR|ERROR|rror" top.log | cut -c1-300 | head -8; tail -5 top.log; fi
done
