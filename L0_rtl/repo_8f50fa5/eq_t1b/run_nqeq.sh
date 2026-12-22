export VERILATOR_ROOT=/tmp/bld/verilator
for cfg in "4 2" "8 4" "4 4" "8 2"; do set -- $cfg
  d=obj_$1_$2; rm -rf $d
  $VERILATOR_ROOT/bin/verilator --binary --timing -j 4 -Wno-fatal -Wno-lint -Wno-style -DCC=$1 -DSS=$2 -DNJ=${NJ:-12} --top-module tb_nq -Mdir $d tb_nq.sv nq_top.v nq_top_old.v rmsnorm.v rowquant.v -I. > $d.log 2>&1 || { echo BUILD_FAIL $cfg; grep -m5 -i error $d.log; continue; }
  for s in 3 7; do timeout 300 ./$d/Vtb_nq +S=$s +verilator+seed+$s | grep -vE "^- |finish" | tail -5; done
done
