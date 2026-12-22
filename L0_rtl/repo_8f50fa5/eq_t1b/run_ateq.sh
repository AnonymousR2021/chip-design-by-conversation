export VERILATOR_ROOT=/tmp/bld/verilator
for cfg in ${CFGS:-4,2 8,4 4,4 8,2 2,4}; do set -- ${cfg/,/ }
  d=obj_at_$1_$2; rm -rf $d
  $VERILATOR_ROOT/bin/verilator --binary --timing -j 4 -Wno-fatal -Wno-lint -Wno-style -DCC=$1 -DSS=$2 -DNJ=${NJ:-12} --top-module tb_at -Mdir $d tb_at.sv attn_top.v attn_top_old.v softmax.v -I. > $d.log 2>&1 || { echo BUILD_FAIL $cfg; grep -m5 -i error $d.log; continue; }
  for s in ${SEEDS:-3 7}; do timeout 600 ./$d/Vtb_at +S=$s +verilator+seed+$s | grep -vE "^- |finish" | tail -5; done
done
