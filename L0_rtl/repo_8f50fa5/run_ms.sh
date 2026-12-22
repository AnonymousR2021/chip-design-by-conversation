#!/bin/bash
cd "$(dirname "$0")"; source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
for c in "1 4 1 1 1" "2 4 1 1 2" "5 4 1 1 3" "5 8 4 1 4" "3 1 2 2 5" "8 6 3 2 6"; do
  set -- $c
  rm -rf sim_build_ms results.xml
  MS_NCH=$1 MS_LAT=$2 MS_THR=$3 MS_SLAT=$4 MS_SEED=$5 make -f Makefile.ms > ms.log 2>&1
  if grep -aq "MEMSYS" ms.log; then grep -a -E "MEMSYS|TESTS=|MEM_SYS_ERROR" ms.log | cut -c1-240
  else echo "config [$c] has no result line:"; grep -a -E "AssertionError|MEM_SYS_ERROR|ERROR|rror" ms.log | cut -c1-240 | head -8; tail -5 ms.log; fi
done
