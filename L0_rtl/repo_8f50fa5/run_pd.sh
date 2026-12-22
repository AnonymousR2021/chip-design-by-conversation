#!/bin/bash
# decode step 5: prefill (causal + KV export) consistent with decode. Per group: R C MB DM H D F I8 NBUF LAT THR WSRC NL SEED
cd "$(dirname "$0")"; source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
python3 mk_loop.py > /dev/null || exit 1
python3 gen_rsqrt_lut.py > /dev/null
[ -f dexp_lut.hex ] || python3 -c "
from gen_exp_lut import exp_lut
open('dexp_lut.hex', 'w').write(''.join('%08x\n' % int(v) for v in exp_lut()))"
for c in "4 4 2 16 2 8 32 1 3 4 1 1 2 5" "8 4 1 16 1 8 8 1 2 4 1 1 2 7" "4 8 2 32 2 16 64 0 3 4 2 0 2 9" "4 4 3 32 4 8 32 1 3 5 1 0 3 11"; do
  set -- $c
  rm -rf sim_build_pd results.xml
  LC_R=$1 LC_C=$2 LC_MB=$3 LC_DM=$4 LC_H=$5 LC_D=$6 LC_F=$7 LC_I8=$8 LC_NBUF=$9 LC_LAT=${10} LC_THR=${11} LC_WSRC=${12} LM_NL=${13} LC_SEED=${14} \
    make -f Makefile.pd > pd.log 2>&1
  if grep -aq "PD R=" pd.log; then grep -a -E "PD R=|prefill \(|TESTS=|MEM_SYS_ERROR|ERROR" pd.log | cut -c1-400
  else echo "config [$c] has no result line:"; grep -a -E "AssertionError|MEM_SYS_ERROR|ERROR|rror" pd.log | cut -c1-300 | head -8; tail -5 pd.log; fi
done
