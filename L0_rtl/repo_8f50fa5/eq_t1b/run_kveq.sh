export VERILATOR_ROOT=/tmp/bld/verilator
for cfg in ${CFGS:-4,2 8,4 4,4 8,2}; do set -- ${cfg/,/ }
  d=obj_kv_$1_$2; rm -rf $d
  $VERILATOR_ROOT/bin/verilator --binary --timing -j 4 -Wno-fatal -Wno-lint -Wno-style -DCC=$1 -DSS=$2 -DNJ=${NJ:-12} --top-module tb_kv -Mdir $d tb_kv.sv kv_prep.v kv_prep_old.v rmsnorm.v rowquant.v vec_misc.v -I. > $d.log 2>&1 || { echo BUILD_FAIL $cfg; grep -m5 -i error $d.log; continue; }
  for s in ${SEEDS:-3 7}; do timeout 600 ./$d/Vtb_kv +S=$s +verilator+seed+$s | grep -vE "^- |finish" | tail -8; done
done
