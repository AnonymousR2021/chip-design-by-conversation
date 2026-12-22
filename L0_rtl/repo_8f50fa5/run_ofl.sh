#!/bin/bash
# per group: C SEED
source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
for c in "1 1" "2 2" "4 3" "8 4"; do
  set -- $c
  rm -rf sim_build_ofl results.xml
  OF_C=$1 OF_SEED=$2 OF_ROWS=40 make -f Makefile.ofl > ofl.log 2>&1
  if grep -aq "OF3LUT C=" ofl.log; then grep -a -E "OF3LUT C=|wrong [1-9]|ERROR" ofl.log | cut -c1-200 | head -5
  else echo "config [$c] has no result line:"; grep -a -E "ERROR|Error|error|assert" ofl.log | cut -c1-200 | head -10; tail -6 ofl.log; fi
done
