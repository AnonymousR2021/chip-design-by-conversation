#!/bin/bash
# N1a new-feature tests: rmsnorm per-channel shift 8 groups + nq 4 groups + mlp 7 groups + full layer 4 groups = 23 groups, all must be bit-identical
source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
echo "== rmsnorm per-channel shift (incl. LayerNorm)"
for c in "4 1" "8 0" "1 1" "16 1"; do set -- $c; for sd in 1 2; do
  rm -rf sim_build_rnch results.xml
  RN_L=$1 RN_PIPE=$2 RN_SEED=$sd RN_ROWS=120 make -f Makefile.rnch > rnch.log 2>&1
  if grep -aq "RNCH L=" rnch.log; then grep -aE "RNCH L=|FAIL=" rnch.log | cut -c1-200 | head -2; else echo "rnch [$c $sd] has no result line:"; grep -aE "Error|ssert" rnch.log | head -4; fi
done; done
echo "== nq_top"; bash run_n1a_nq.sh 2>&1 | grep -aE "NQ R=|FAIL=|no result line"
echo "== mlp_top"; bash run_n1a_mlp.sh 2>&1 | grep -aE "MLP R=|FAIL=|no result line"
echo "== layer_core"; bash run_n1a_lc.sh 2>&1 | grep -aE "LC R=|FAIL=|no result line"
