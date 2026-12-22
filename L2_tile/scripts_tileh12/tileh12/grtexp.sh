#!/bin/bash
#SBATCH -J npu_grtexp
#SBATCH -p day
#SBATCH -c 12
#SBATCH --mem=96G
#SBATCH -t 2:00:00
#SBATCH -o logs/npu/grtexp_%j.txt
# grtexp (read-only experiment, does not write back the tile results): from the same post-CTS starting point of the tile (4_cts.odb), run global routing once with each of several settings and compare
#   (1) which layers the long wires (pln* wires from repeater planning) are assigned to  (2) SS internal setup under global-route estimated parasitics (worst / violation count / worst few endpoints).
#   Why: the worst paths of tilev12 / v12b (ow_we -> uq[278], sel_ow -> uq[159]) run on M2 / M3 (about 0.9 ps/um), while M7 ~ M9 are used only 1 ~ 4%.
#   This OpenROAD has no command to assign layers per net; what is available is per-layer capacity reduction (set_global_routing_layer_adjustment) and -critical_nets_percentage.
#   Same steps as ORFS global_route.tcl: load_design 4_cts -> PRE GLOBAL_ROUTE hook -> pin_access -> global_route (same GLOBAL_ROUTE_ARGS);
#   no repair afterwards (only the layer assignment itself is compared). One openroad per setting, run in parallel.
#   Settings: v0 = as is; a1 = M2 / M3 0.6, M4 0.5; a2 = M2 / M3 0.8, M4 0.7, M5 0.5; c30 = as is + -critical_nets_percentage 30
#   Usage: OUT=$SCR/tilev12 sbatch grtexp.sh
NPU=${NPU:-$HOME/npu}
source $NPU/npu_env.sh
SIF=$NPU/images/orfs.sif; SCR=${SCR:-/scratch/$USER}; G=${OUT:-$SCR/tilev12}; NC=${SLURM_CPUS_PER_TASK:-12}
D=asap7/npu_tile/base; S=$G/orfs/results/$D; X=$G/grtexp
VARS=${VARS:-v0 a1 a2 c30}
ORFS0="cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; }"
MK="make -C flow DESIGN_CONFIG=/gds/config.mk WORK_HOME=/gds/orfs NUM_CORES=$NC"
echo "start $(date)  node $(hostname)  tile $G  settings: $VARS"
for f in $S/4_cts.odb $S/4_cts.sdc $G/config.mk; do [ -s $f ] || { echo "missing $f <<<"; exit 1; }; done
rm -rf $X; mkdir -p $X
apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && $MK vars" > $X/vars.txt 2>&1
VS=/gds/orfs/objects/$D/vars.sh; [ -s $G/orfs/objects/$D/vars.sh ] || { tail -10 $X/vars.txt; echo "make vars failed <<<"; exit 1; }
for v in $VARS; do
  case $v in
    v0)  ADJ=""; CRIT="" ;;
    a1)  ADJ="set_global_routing_layer_adjustment M2 0.6; set_global_routing_layer_adjustment M3 0.6; set_global_routing_layer_adjustment M4 0.5"; CRIT="" ;;
    a2)  ADJ="set_global_routing_layer_adjustment M2 0.8; set_global_routing_layer_adjustment M3 0.8; set_global_routing_layer_adjustment M4 0.7; set_global_routing_layer_adjustment M5 0.5"; CRIT="" ;;
    c30) ADJ=""; CRIT="-critical_nets_percentage 30" ;;
    *) echo "unknown setting $v <<<"; exit 1 ;;
  esac
  cat > $X/$v.tcl << TCL
source \$::env(SCRIPTS_DIR)/load.tcl
erase_non_stage_variables grt
load_design 4_cts.odb 4_cts.sdc
source_step_tcl PRE GLOBAL_ROUTE
$ADJ
puts "EXPSET $v adj {$ADJ} crit {$CRIT}"
set res_aware ""; append_env_var res_aware ENABLE_RESISTANCE_AWARE -resistance_aware 0
set additional_args ""
append_env_var additional_args dbProcessNode -db_process_node 1
append_env_var additional_args VIA_IN_PIN_MIN_LAYER -via_in_pin_bottom_layer 1
append_env_var additional_args VIA_IN_PIN_MAX_LAYER -via_in_pin_top_layer 1
pin_access {*}\$additional_args
global_route -congestion_report_file /gds/grtexp/$v.cong.rpt -congestion_iterations 30 {*}\$::env(GLOBAL_ROUTE_ARGS) {*}\$res_aware $CRIT
write_guides /gds/grtexp/$v.guide
set_propagated_clock [all_clocks]
estimate_parasitics -global_routing
set ps [find_timing_paths -path_delay max -corner wc -from [get_clocks clk] -to [get_clocks clk] -group_path_count 100000 -endpoint_path_count 1 -slack_max 100]
set n0 0; set n100 [llength \$ps]; set ws none
foreach p \$ps { set s [get_property \$p slack]; if {\$s < 0} { incr n0 }; if {\$ws eq "none" || \$s < \$ws} { set ws \$s } }
puts "EXP $v ws \$ws n0 \$n0 n100 \$n100"
set L {}; foreach p \$ps { lappend L [list [get_property \$p slack] [get_full_name [get_property \$p startpoint]] [get_full_name [get_property \$p endpoint]]] }
set k 0
foreach e [lsort -real -index 0 \$L] { if {[incr k] > 8} break; puts "EXPEND $v [format %.1f [lindex \$e 0]] [lindex \$e 1] -> [lindex \$e 2]" }
puts "==END=="
TCL
  apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && source $VS > /dev/null && cd /OpenROAD-flow-scripts/flow && export RESULTS_DIR=/gds/orfs/results/$D LOG_DIR=/gds/grtexp REPORTS_DIR=/gds/grtexp && openroad -no_splash -exit /gds/grtexp/$v.tcl" > $X/$v.txt 2>&1 &
done
wait
echo "== results (global-route estimated parasitics, SS internal setup; excluding later repair)  $(date +%H:%M)"
for v in $VARS; do
  grep -a "^EXP \|GRT-0018\|^\[ERROR" $X/$v.txt | sed 's/^/   /'
  grep -q "==END==" $X/$v.txt || { echo "   $v did not finish, last 12 lines: <<<"; tail -12 $X/$v.txt | sed 's/^/      /'; }
done
echo "== repeater wires (pln*) and all signal wires: which layers global routing assigns the length to (total guide length, um)"
python3 - $X $VARS << 'PY'
import sys, re
from collections import defaultdict
X = sys.argv[1]
for v in sys.argv[2:]:
    try: lines = open(f"{X}/{v}.guide").read().split("\n")
    except OSError: print(f"   {v}: no guide"); continue
    P = defaultdict(float); A = defaultdict(float); net = None
    for ln in lines:
        t = ln.split()
        if len(t) == 1 and t[0] not in "()": net = t[0]; continue
        if len(t) == 5:
            x0, y0, x1, y1 = map(int, t[:4]); L = max(abs(x1 - x0), abs(y1 - y0)) / 1000.0; lay = t[4]   # guides are grid rectangles; take the long side as the length
            A[lay] += L
            if net and net.startswith("pln"): P[lay] += L
    def fmt(D):
        tot = sum(D.values()) or 1
        low = sum(D[k] for k in ("M2", "M3", "M4")); high = sum(D[k] for k in ("M7", "M8", "M9"))
        return f"M2-M4 {100 * low / tot:4.1f}% | M5-M6 {100 * (D['M5'] + D['M6']) / tot:4.1f}% | M7-M9 {100 * high / tot:4.1f}%  (total {tot:.0f})"
    print(f"   {v:4s} repeater wires {fmt(P)}")
    print(f"   {'':4s} all wires {fmt(A)}")
PY
grep -a "^EXPEND" $X/*.txt | sed 's|^.*/||; s/^/   /' | head -40
echo "end $(date)"
