#!/bin/bash
#SBATCH -J npu_eco11
#SBATCH -p scavenge,day
#SBATCH --requeue
#SBATCH -c 12
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH -o logs/npu/eco11_%j.txt
# tile post-route hold ECO (as step_eco24.sh did for hard-block rounds 24 / 25b, which is how the 6 FF hold violations there were fixed).
#   tilev11e signoff: setup +97.1, transition 0, pairs all positive, DRC 0, LEC passed; only internal hold FF -22.8 remains (gsta11: 10 paths, all u_dl -> hard-block inputs,
#   repaired to about +20 after CTS, dropped about 43 ps after routing). ORFS does not repair hold after detailed routing; a global margin (11c's HM 60) fixes one thing and breaks another.
#   Method: 1) read the source 5_2_route.odb + 6_final.spef (written by fin10); both SS (wc) / FF (bc) corners use this SPEF
#         2) report pre-ECO hold (FF must match the signoff -22.8); period unchanged (1429 ps, setup still +97), -setup_margin SM protects setup
#         3) repair_timing -hold -hold_margin HM (default 20) -max_buffer_percent MBP (default 1%) -- uses ORFS's 5_route.sdc,
#            where I/O hold is a false_path, so only internal paths are repaired
#         4) detailed_placement + check_placement, remove old signal wiring (power / ground untouched), save as 4_cts.odb; ORFS continues from global routing to the end
#   Afterwards as in the full flow: ORFS stops at LEC (copied u_dl) -> lec10 + fin10 (OUT=this directory).
#   Usage: OUT=$SCR/tilev11f sbatch step_eco11.sh     (DRY=1: trial repair only, look at the numbers, no results written, no rerouting)
NPU=${NPU:-$HOME/npu}
source $NPU/npu_env.sh
SIF=$NPU/images/orfs.sif; NC=${SLURM_CPUS_PER_TASK:-12}; SCR=${SCR:-/scratch/$USER}
SRC=${SRC:-$SCR/tilev11e}; G=${OUT:-$SCR/tilev11f}
HM=${HM:-20}; MBP=${MBP:-1}; SM=${SM:-50}; PREBC=${PREBC:--22.8}
D=asap7/npu_tile/base; R=$G/orfs/reports/$D; S=$G/orfs/results/$D; LG=$G/orfs/logs/$D; SS0=$SRC/orfs/results/$D
ORFS0="cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; }"
MK="make -C flow DESIGN_CONFIG=/gds/config.mk WORK_HOME=/gds/orfs NUM_CORES=$NC"
echo "start $(date)  node $(hostname)  CPU $NC  source $SRC -> $G  hold margin $HM ps, buffer limit $MBP%, setup protection $SM ps"
[ "$(readlink -f $SRC)" != "$(readlink -f $G)" ] || { echo "OUT cannot be the same directory as the source <<<"; exit 1; }
for f in $SRC/config.mk $SS0/4_cts.odb $SS0/4_cts.sdc $SS0/5_2_route.odb $SS0/5_route.sdc $SS0/6_final.spef; do [ -s $f ] || { echo "source has no $f <<<"; exit 1; }; done
grep -q "CORNERS" $SRC/config.mk || echo "   [note] source config.mk does not set CORNERS; see the make vars check below"

echo "== 1) copy the source up to the clock tree (keeping timestamps) + 5_2_route.odb / 5_route.sdc / 6_final.spef"
rm -rf $G; mkdir -p $G
tar -C $SRC --exclude='*/base/5_*' --exclude='*/base/6_*' --exclude='*/base/eco_in' --exclude='*/route.guide' --exclude='*.gds' \
    --exclude='./gsta_*' --exclude='./sta_*' -cf - . | tar -C $G -xpf - || { echo "copy failed <<<"; exit 1; }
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
puts "PERIOD [get_property [get_clocks clk] period]"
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

echo "== 3) OpenROAD ECO (post-route + SPEF, two corners -> internal hold repair only -> legalize placement -> remove old wiring -> 4_cts.odb)  $(date +%H:%M)"
apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && source $VS > /dev/null && cd /OpenROAD-flow-scripts/flow && export ECO_DRY=${DRY:-0} RESULTS_DIR=/gds/orfs/results/$D OBJECTS_DIR=/gds/orfs/objects/$D REPORTS_DIR=/gds/orfs/reports/$D LOG_DIR=/gds/orfs/logs/$D && mkdir -p \$REPORTS_DIR \$LOG_DIR && openroad -no_splash -threads $NC -exit /gds/eco.tcl" > $G/eco.txt 2>&1
rc=$?; echo "   end $(date +%H:%M)  (exit code $rc)"
grep -E "^(STEP|CORNERS|PRE|POST|LEGAL|PERIOD|ECO|REPAIRERR|PLACEERR)|RSZ-00(32|46|60|66)|ERROR" $G/eco.txt | head -30 | sed 's/^/   /'
v() { awk -v t=$1 -v c=$2 -v k=$3 '$1==t && $2==c {for(i=3;i<NF;i++) if($i==k){print $(i+1); exit}}' $G/eco.txt; }
ok=1
echo "== gate (a): pre-ECO FF internal hold matches the source signoff ($PREBC, +-8 ps)?"
a=$(v PRE bc hold); awk -v a="${a:-x}" -v e=$PREBC 'BEGIN{exit !(a+0==a && a > e-8 && a < e+8)}' || { echo "   bc corner pre-ECO hold ${a:-not read}, expected $PREBC <<<"; ok=0; }
[ $ok = 1 ] || { echo "   failed -- stopping here; last 20 lines:"; tail -20 $G/eco.txt; exit 1; }
echo "   passed (SS corner pre-ECO hold $(v PRE wc hold), for reference only)"
echo "== gate (b): after ECO internal hold >= 0 in both corners, SS internal setup >= 0, placement legal?"
for c in wc bc; do a=$(v POST $c hold); awk -v a="${a:-x}" 'BEGIN{exit !(a+0==a && a >= 0)}' || { echo "   $c corner post-ECO hold ${a:-not read} < 0 <<<"; ok=0; }; done
s=$(v POST wc setup); awk -v s="${s:-x}" 'BEGIN{exit !(s+0==s && s >= 0)}' || { echo "   SS internal setup ${s:-not read} < 0 <<<"; ok=0; }
echo "   SS internal setup after ECO ${s:-?} ps (before $(v PRE wc setup))"
if [ "${DRY:-0}" = 1 ]; then [ $ok = 1 ] && echo "== DRY=1: ECO tried, results not written, no rerouting  $(date)" || echo "== DRY=1: gate b failed"; exit 0; fi
grep -q "^STEP legal" $G/eco.txt || { echo "   placement check failed"; ok=0; }
grep -q "^STEP written" $G/eco.txt && [ -s $S/4_cts.odb ] || { echo "   4_cts.odb not written"; ok=0; }
[ $ok = 1 ] || { echo "   failed -- stopping here; last 20 lines:"; tail -20 $G/eco.txt; exit 1; }
echo "   passed"

echo "== 4) ORFS: global route -> detailed route -> fill -> reports (same flow as tilev11e; expected to stop at LEC at the end, then lec10 + fin10)  $(date +%H:%M)"
apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && $MK finish" > $G/2_orfs.txt 2>&1; rc=$?
echo "   ORFS exit code $rc  $(date +%H:%M)"
grep -h "RSZ-0046\|RSZ-0032" $LG/5_1_grt.log 2>/dev/null | sed 's/^/   hold repair after global route: /'
grep -h "Number of violations" $LG/5_2_route.log 2>/dev/null | tail -1 | sed 's/^/   last detailed-route iteration: /'
if [ -s $R/5_route_drc.rpt ]; then echo "   DRC: $(grep -c "violation type" $R/5_route_drc.rpt)"; else echo "   DRC: 0 (no 5_route_drc.rpt)"; fi
if grep -q "run_lec_test" $G/2_orfs.txt; then echo "   stopped at LEC (expected: copied u_dl) -> next: OUT=$G sbatch lec10.sh, then fin10.sh"
elif [ $rc -ne 0 ]; then echo "!! ORFS stopped elsewhere, last 40 lines: <<<"; tail -40 $G/2_orfs.txt; exit 1; fi
[ -s $S/5_2_route.odb ] || { echo "   no 5_2_route.odb <<<"; exit 1; }
echo "end $(date)"
