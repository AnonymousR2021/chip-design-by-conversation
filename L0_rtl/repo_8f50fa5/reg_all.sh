#!/bin/bash
# all chip3 regressions: each script reports passed / failed counts, prints the last lines on failure
cd "$(dirname "$0")"; source ~/chip/venv/bin/activate
for s in run_ms.sh run_vu.sh run_gvm.sh run_dam.sh run_kvw.sh run_dc.sh run_ld.sh run_pd.sh run_rn.sh run_ln.sh run_nq.sh run_mlp.sh run_blk.sh run_ls.sh run_qkn.sh run_gv.sh run_da.sh run_ofl.sh run_lc.sh run_lc_silu.sh reg_lm2.sh; do
  [ -f $s ] || { echo "$s: does not exist"; continue; }
  out=$(bash $s 2>&1); p=$(echo "$out" | grep -a -c "PASS=1 FAIL=0"); f=$(echo "$out" | grep -a -c -E "FAIL=[1-9]|no result|rror")
  printf "%-16s passed %2d  failed %2d\n" $s $p $f
  [ "$f" != 0 -o "$p" == 0 ] && echo "$out" | tail -6
done
