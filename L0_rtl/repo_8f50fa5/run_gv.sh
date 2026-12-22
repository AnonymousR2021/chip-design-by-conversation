#!/bin/bash
# per group: NL SEED IDLE
source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
CFGS=(
 "4 1 0.0"
 "4 2 0.3"
 "8 3 0.3"
 "8 4 0.6"
 "16 5 0.3"
)
for c in "${CFGS[@]}"; do
  set -- $c
  rm -rf sim_build_gv results.xml
  GV_NL=$1 GV_SEED=$2 GV_IDLE=$3 GV_NCFG=12 make -f Makefile.gv > gv.log 2>&1
  if grep -aq "GV NL=" gv.log; then grep -a -E "GV NL=|cfg0:|ERROR" gv.log | cut -c1-200 | head -4
  else echo "config [$c] has no result line:"; grep -a -E "ERROR|Error|error|assert" gv.log | cut -c1-200 | head -10; tail -6 gv.log; fi
done
