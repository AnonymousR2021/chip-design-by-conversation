#!/bin/bash
# per group: DL HG SEED IDLE
source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
python3 -c "
from gen_exp_lut import exp_lut
L = [int(v) for v in exp_lut()]
assert len(L) == 112, len(L)
assert min(L) >= 0 and max(L) < (1 << 32), (min(L), max(L))
open('dexp_lut.hex', 'w').write(''.join('%08x\n' % v for v in L))
print('dexp_lut.hex: 112 entries, max', max(L))
" || exit 1
CFGS=(
 "4 1 1 0.0"
 "4 2 2 0.3"
 "8 2 3 0.3"
 "8 4 4 0.5"
 "4 4 5 0.3"
)
for c in "${CFGS[@]}"; do
  set -- $c
  rm -rf sim_build_da results.xml
  DA_DL=$1 DA_HG=$2 DA_SEED=$3 DA_IDLE=$4 DA_NCFG=10 make -f Makefile.da > da.log 2>&1
  if grep -aq "DA DL=" da.log; then grep -a -E "DA DL=|cfg0:|ERROR" da.log | cut -c1-200 | head -4
  else echo "config [$c] has no result line:"; grep -a -E "ERROR|Error|error|assert" da.log | cut -c1-200 | head -10; tail -6 da.log; fi
done
