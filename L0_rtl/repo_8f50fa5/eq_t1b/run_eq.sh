# Usage: ./run_eq.sh pj|mlp  (old/new equivalence, 4 C/S combinations x 2 seeds)
export VERILATOR_ROOT=/tmp/bld/verilator
t=$1
for cfg in "4 2" "8 4" "4 4" "8 2"; do set -- $cfg
  d=obj_${t}_$1_$2; rm -rf $d
  $VERILATOR_ROOT/bin/verilator --binary --timing -j 4 -Wno-fatal -Wno-lint -Wno-style -DCC=$1 -DSS=$2 -DNJ=${NJ:-12} --top-module tb_$t -Mdir $d tb_$t.sv ${t}_top.v ${t}_top_old.v rmsnorm.v rowquant.v vec_misc.v -I. > $d.log 2>&1 || { echo BUILD_FAIL $t $cfg; grep -m5 -i error $d.log; continue; }
  for s in 3 7; do timeout 600 ./$d/Vtb_$t +S=$s +verilator+seed+$s | grep -vE "^- |finish" | tail -5; done
done
