export VERILATOR_ROOT=/tmp/bld/verilator
V="$VERILATOR_ROOT/bin/verilator --binary --timing -j 2 -Wno-fatal -Wno-lint -Wno-style -I."
GEMM_N="array_ov3.v array_sk3.v outfuse3.v tile5.v gemm_top5.v"; GEMM_O="array_ov3_o.v array_sk3_o.v outfuse3_o.v tile5_o.v gemm_top5_o.v"
for cfg in ${CFGS:-4,2 8,4 8,2}; do set -- ${cfg/,/ }
  d=o_g_$1_$2; $V -DCC=$1 -DSS=$2 -DNJ=${NJ:-8} --top-module tb_mlpg -Mdir $d tb_mlpg.sv mlp_top.v mlp_top_o.v rmsnorm.v rowquant.v vec_misc.v $GEMM_N $GEMM_O > $d.log 2>&1 || { echo BUILD_FAIL mlpg $cfg; grep -m5 -i error $d.log; }
  for s in 3 7; do timeout 900 ./$d/Vtb_mlpg +S=$s +verilator+seed+$s | grep -E "EQUIV|cycles differ|differ" | head -3; done
  for t in nq pj mlp kv; do
    case $t in nq) F="nq_top.v nq_top_o.v rmsnorm.v rowquant.v";; pj) F="pj_top.v pj_top_o.v rowquant.v";; mlp) F="mlp_top.v mlp_top_o.v rmsnorm.v rowquant.v vec_misc.v";; kv) F="kv_prep.v kv_prep_o.v rmsnorm.v rowquant.v vec_misc.v";; esac
    d=o_${t}_$1_$2; $V -DCC=$1 -DSS=$2 -DNJ=${NJ:-8} --top-module tb_$t -Mdir $d tb_$t.sv $F > $d.log 2>&1 || { echo BUILD_FAIL $t $cfg; grep -m5 -i error $d.log; continue; }
    timeout 900 ./$d/Vtb_$t +S=5 +verilator+seed+5 | grep -E "EQUIV|more [1-9-]|total cycles" | head -4
  done
done
