#!/bin/bash
#SBATCH -J npu_eco24
#SBATCH -p day
#SBATCH -c 16
#SBATCH --mem=180G
#SBATCH -t 23:59:00
#SBATCH -o logs/npu/eco24_%j.txt
# Round 24 = round 22 + post-route hold ECO (for the final version). Round-22 signoff: SS 877 MHz, clock 41 mW, DRC 0, internal hold SS -11 / TT -11 / FF -39 ps (31 paths).
#   Root cause: ORFS's last hold repair is after global routing (estimated wire delay); after detailed routing the real RC changes by tens of ps, and ORFS does not repair again after detailed routing (checked detail_route.tcl).
#   Round 23 showed a global margin does not work (margin 90 -> 330,000 buffers, no GDS). Industry practice: use post-route real parasitics (SPEF) and fix only the endpoints that really fail.
#   Method (as in round 8a, made multi-corner):
#     1) read round-22 5_2_route.odb + 6_final.spef; both SS (wc) and FF (bc) corners use this SPEF
#     2) first report pre-ECO hold per corner (must match round-22 signoff), then temporarily change the clock period to 1250 ps (800 MHz target) and use -setup_margin 100
#        to protect setup (i.e. no path may become slower than 1150 ps ≈ 870 MHz); at 1000 ps round-22 setup is already negative, so without this change all hold fixes would be rejected
#     3) repair_timing -hold -hold_margin HM (default 20 ps; only endpoints within 20 ps of 0 are touched), buffer limit MBP% (default 1%)
#     4) detailed_placement + check_placement, remove old signal wiring (power / ground untouched), save as 4_cts.odb; ORFS continues from global routing to the end
#   Gates: (a) pre-ECO hold matches round-22 signoff (b) after ECO hold >= 0 in both corners, SS setup >= 860 MHz, placement legal (c) final DRC / antenna
#   Second pass (if a few violations remain after rerouting): SRC=$SCR/eco24 OUT=$SCR/eco24b sbatch step_eco24.sh  (gate a uses PREWC / PREBC to change the expectation)
NPU=${NPU:-$HOME/npu}
source $NPU/npu_env.sh
CH=$(readlink -f $NPU/chip3); SIF=$NPU/images/orfs.sif; NC=${SLURM_CPUS_PER_TASK:-16}; SCR=${SCR:-/scratch/$USER}
SRC=${SRC:-$SCR/gds_F2-n_r22}; G=${OUT:-$SCR/eco24}; GR=$CH/syn/gds_F2-n_$(basename $G)_res
HM=${HM:-20}; MBP=${MBP:-1}; EPER=${EPER:-1250}; SM=${SM:-100}
PREWC=${PREWC:--11}; PREBC=${PREBC:--39}          # internal hold of round-22 signoff (SS / FF); gate a allows +-8 ps
D=asap7/gemm16x16x8/base; R=$G/orfs/reports/$D; S=$G/orfs/results/$D; LG=$G/orfs/logs/$D; SS0=$SRC/orfs/results/$D
ORFS0="cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; }"
MK="make -C flow DESIGN_CONFIG=/gds/config.mk WORK_HOME=/gds/orfs NUM_CORES=$NC"
echo "start $(date)  node $(hostname)  CPU $NC  source $SRC -> $G  hold margin $HM ps, buffer limit $MBP%, ECO period $EPER ps, setup protection $SM ps"
for f in $SRC/config.mk $SS0/4_cts.odb $SS0/4_cts.sdc $SS0/5_2_route.odb $SS0/5_route.sdc $SS0/6_final.spef $SS0/6_final.gds; do [ -s $f ] || { echo "source has no $f <<<"; exit 1; }; done
grep -q "^export CORNERS = wc bc" $SRC/config.mk || { echo "source config.mk has no CORNERS = wc bc <<<"; exit 1; }
grep -q "set_false_path -hold -to \[all_outputs\]" $SRC/constraint.sdc || { echo "source constraint.sdc lacks the I/O-hold-not-repaired setting <<<"; exit 1; }

echo "== 1) copy the source up to the clock tree (keeping timestamps) + 5_2_route.odb / 5_route.sdc / 6_final.spef"
rm -rf $G; mkdir -p $G
tar -C $SRC --exclude='./signoff' --exclude='./mcsta' --exclude='./cpath*' --exclude='./eco.*' --exclude='*/base/5_*' --exclude='*/base/6_*' \
    --exclude='*/base/eco_in' --exclude='*/route.guide' --exclude='*.gds' -cf - . | tar -C $G -xpf - || { echo "copy failed <<<"; exit 1; }
mkdir -p $S/eco_in && cp -a $SS0/5_2_route.odb $SS0/5_route.sdc $SS0/6_final.spef $S/eco_in/ || { echo "copying 5_2_route / SPEF failed <<<"; exit 1; }
n56=$(find $G/orfs -name '[56]_*' -not -path '*/eco_in/*' | wc -l)
[ -s $S/4_cts.odb ] && [ -s $S/4_cts.sdc ] && [ "$n56" = 0 ] || { echo "copy is wrong (4_cts.odb / 4_cts.sdc / $n56 files starting with 5 or 6 remain) <<<"; exit 1; }
mv $S/4_cts.odb $S/eco_in/4_cts_src.odb
echo "   the source 4_cts.odb goes into eco_in/; the ECO result will be written as a new 4_cts.odb"

echo "== 2) make vars"
apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && $MK vars" > $G/vars.txt 2>&1
VSH=$G/orfs/objects/$D/vars.sh; VS=/gds/orfs/objects/$D/vars.sh
[ -s "$VSH" ] && grep -qE "^export CORNERS=.?wc bc" $VSH || { tail -15 $G/vars.txt; echo "make vars is wrong (no vars.sh or CORNERS is not wc bc) <<<"; grep CORNER $VSH 2>/dev/null | head -3; exit 1; }

cat > $G/eco.tcl << TCLEOF
source \$::env(SCRIPTS_DIR)/load.tcl
load_design eco_in/5_2_route.odb eco_in/5_route.sdc
set_propagated_clock [all_clocks]
if {[catch {set cn {}; foreach c [sta::corners] { lappend cn [\$c name] }}] || [llength \$cn] == 0} { set cn {wc bc} }
puts "CORNERS \$cn"
foreach c \$cn { read_spef -corner \$c \$::env(RESULTS_DIR)/eco_in/6_final.spef }
puts "STEP loaded"
proc ws {dly c} {
  set m none
  foreach p [find_timing_paths -path_delay \$dly -corner \$c -from [get_clocks clk] -to [get_clocks clk] -group_path_count 1 -endpoint_path_count 1] {
    set s [get_property \$p slack]; if {\$m eq "none" || \$s < \$m} { set m \$s }
  }
  return \$m
}
proc nv {c} { return [llength [find_timing_paths -path_delay min -corner \$c -from [get_clocks clk] -to [get_clocks clk] -slack_max 0 -group_path_count 100000 -endpoint_path_count 1]] }
proc rep {tag} {
  global cn
  foreach c \$cn { puts "\$tag \$c hold [ws min \$c] viol [nv \$c] setup [ws max \$c]" }
}
rep PRE
# period temporarily changed to $EPER ps (only in this process, not written to the SDC); hold checks do not depend on the period
set wf [get_property [get_clocks clk] period]
create_clock -name clk -period $EPER [get_ports clk]
if {[llength [get_clocks -quiet vclk]]} { create_clock -name vclk -period $EPER }
set_propagated_clock [get_clocks clk]
puts "PERIOD \$wf -> [get_property [get_clocks clk] period]"
rep MID
set n0 [llength [get_cells -hier *]]
if {[catch {repair_timing -hold -hold_margin $HM -setup_margin $SM -max_buffer_percent $MBP -verbose} e]} { puts "REPAIRERR \$e" }
set n1 [llength [get_cells -hier *]]
rep POST
puts "ECO cells_added [expr {\$n1 - \$n0}] of \$n0"
if {[info exists ::env(ECO_DRY)] && \$::env(ECO_DRY) == 1} { puts "STEP dry"; exit 0 }
detailed_placement
if {[catch {check_placement -verbose} e]} { puts "PLACEERR \$e"; exit 1 }
puts "STEP legal"
rep LEGAL
set nw 0
foreach net [[ord::get_db_block] getNets] {
  set t [\$net getSigType]
  if {\$t eq "POWER" || \$t eq "GROUND"} { continue }
  set w [\$net getWire]
  if {\$w ne "NULL"} { odb::dbWire_destroy \$w; incr nw }
}
puts "STEP stripped \$nw"
write_db \$::env(RESULTS_DIR)/4_cts.odb
puts "STEP written"
TCLEOF

echo "== 3) OpenROAD ECO (post-route + SPEF, two corners -> hold repair only -> legalize placement -> remove old wiring -> 4_cts.odb)  $(date +%H:%M)"
apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && source $VS > /dev/null && cd /OpenROAD-flow-scripts/flow && export ECO_DRY=${DRY:-0} RESULTS_DIR=/gds/orfs/results/$D OBJECTS_DIR=/gds/orfs/objects/$D REPORTS_DIR=/gds/orfs/reports/$D LOG_DIR=/gds/orfs/logs/$D && mkdir -p \$REPORTS_DIR \$LOG_DIR && openroad -no_splash -threads $NC -exit /gds/eco.tcl" > $G/eco.txt 2>&1
rc=$?; echo "   end $(date +%H:%M)  (exit code $rc)"
grep -E "^(STEP|CORNERS|PRE|MID|POST|LEGAL|PERIOD|ECO|REPAIRERR|PLACEERR)|RSZ-00(32|46|60|66)|ERROR" $G/eco.txt | head -30 | sed 's/^/   /'
echo "== gate (a): pre-ECO hold matches the source signoff (SS $PREWC / FF $PREBC, +-8 ps)?"
v() { awk -v t=$1 -v c=$2 -v k=$3 '$1==t && $2==c {for(i=3;i<NF;i++) if($i==k){print $(i+1); exit}}' $G/eco.txt; }
ok=1
for cc in "wc $PREWC" "bc $PREBC"; do set -- $cc
  a=$(v PRE $1 hold); awk -v a="${a:-x}" -v e=$2 'BEGIN{exit !(a+0==a && a > e-8 && a < e+8)}' || { echo "   $1 corner pre-ECO hold ${a:-not read}, expected $2 <<<"; ok=0; }
done
[ $ok = 1 ] || { echo "   failed -- stopping here; last 20 lines:"; tail -20 $G/eco.txt; exit 1; }
echo "   passed"
echo "== gate (b): after ECO hold >= 0 in both corners, SS setup >= 860 MHz (period $EPER), placement legal?"
for c in wc bc; do a=$(v POST $c hold); awk -v a="${a:-x}" 'BEGIN{exit !(a+0==a && a >= 0)}' || { echo "   $c corner post-ECO hold ${a:-not read} < 0 <<<"; ok=0; }; done
s=$(v POST wc setup); awk -v s="${s:-x}" -v p=$EPER 'BEGIN{exit !(s+0==s && 1e6/(p-s) >= 860)}' || { echo "   SS setup ${s:-not read} -> below 860 MHz <<<"; ok=0; }
[ -n "$s" ] && awk -v s="$s" -v p=$EPER 'BEGIN{printf "   SS internal setup %s ps (period %d) -> about %.0f MHz\n", s, p, 1e6/(p-s)}'
if [ "${DRY:-0}" = 1 ]; then [ $ok = 1 ] && echo "== DRY=1: ECO tried, results not written, no rerouting  $(date)" || echo "== DRY=1: gate b failed"; exit 0; fi
grep -q "^STEP legal" $G/eco.txt || { echo "   placement check failed"; ok=0; }
grep -q "^STEP written" $G/eco.txt && [ -s $S/4_cts.odb ] || { echo "   4_cts.odb not written"; ok=0; }
[ $ok = 1 ] || { echo "   failed -- stopping here; last 20 lines:"; tail -20 $G/eco.txt; exit 1; }
echo "   passed"

echo "== 4) ORFS: global route -> detailed route -> fill -> GDS (same flow as round 22)  $(date +%H:%M)"
apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && $MK finish" > $G/2_orfs.txt 2>&1; rc=$?
echo "   ORFS exit code $rc  $(date +%H:%M)"
grep -h "RSZ-0046\|RSZ-0032" $LG/5_1_grt.log 2>/dev/null | sed 's/^/   hold repair after global route: /'
[ $rc -eq 0 ] || { echo "!! ORFS stopped midway, last 40 lines:"; tail -40 $G/2_orfs.txt; }
echo "== 5) results"
[ -f $S/6_final.gds ] && echo "   GDS: $(ls -la $S/6_final.gds | awk '{printf "%.0f MB", $5/1048576}')  $S/6_final.gds" || echo "   no GDS <<<"
F=$R/6_finish.rpt
[ -f $F ] && grep "^clk period_min" $F | head -1 | sed 's/^/   final (SS corner, ORFS own report) /'
grep -h "Number of violations" $LG/5_2_route.log 2>/dev/null | tail -1 | sed 's/^/   last detailed-route iteration: /'
if [ -s $R/5_route_drc.rpt ]; then echo "   DRC: $(grep -c "violation type" $R/5_route_drc.rpt)"; else echo "   DRC: 0"; fi
grep -h "ANT-000[12]" $LG/5_*.log $LG/6_*.log 2>/dev/null | tail -2 | sed 's/^/   antenna: /'
mkdir -p $GR && cp -r $R $LG $GR/ 2>/dev/null && cp $G/2_orfs.txt $G/eco.txt $G/config.mk $GR/ 2>/dev/null && echo "   reports copied back to $GR"
[ -f $S/6_final.gds ] || exit 1
echo "end $(date)"
