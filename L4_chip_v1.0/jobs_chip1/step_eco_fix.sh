#!/bin/bash
# step_eco_fix.sh -- 5b patch (one bigmem job): on the ECO version of 4_cts.odb, add the 7 cells that were not inserted during the 37430744 replay
#   Reason: the tool automatically added a hierarchy prefix and a numeric suffix to new cells (eco_slew_1059 -> K[5].../eco_slew_1059225603),
#         so the 7 commands "attached after the previous new cell" (get_pins eco_xxx/A) could not find the name, inserted nothing and reported no error
#   Fix (not relying on names; walking back from the endpoint through the circuit and taking cell objects directly):
#     hold: K[4].u_r/q[18] gets N18 (5) more HB4 in series, K[4].u_r/q[156] gets N156 (4) more HB4 (added at the very front of the existing HB chain)
#     slew: the one in eco_cmds "attached after eco_slew": find the first-stage eco_slew BUFx5 and insert another BUFx5 at its input (position as in the original command)
#   then detailed_placement -> write to disk -> check_placement -> swap 4_cts.odb -> step_chip RESUME=grt DRY=6 -> step_rcx
#   Safe to rerun: the first time, the ECO version of 4_cts.odb is saved as keep_pre_eco/4_cts_eco1.odb, and every later run starts from it
NPU=${NPU:-$HOME/npu}; SIF=$NPU/images/orfs.sif; SCR=${SCR:-/scratch/$USER}
J=${JOBS:-$NPU/jobs/chip1}; G=${OUT:-$SCR/chip4}; NC=${SLURM_CPUS_PER_TASK:-8}; N18=${N18:-5}; N156=${N156:-4}
S=$G/orfs/results/asap7/npu_chip/base; K=$G/keep_pre_eco
ORFS0="cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; }"
MK="make -C flow DESIGN_CONFIG=/gds/config.mk WORK_HOME=/gds/orfs NUM_CORES=$NC"
VARS='GPL_ROUTABILITY_DRIVEN=0 SKIP_ANTENNA_REPAIR=1 SKIP_INCREMENTAL_REPAIR=1 SETUP_SLACK_MARGIN=-650'
echo "== 5b patch  $(date)  node $(hostname)  CPU $NC  q[18] +$N18  q[156] +$N156"
[ -s $K/4_cts.odb ] && [ -s $K/5_2_route.odb ] || { echo "no originals in keep_pre_eco (4_cts / 5_2_route) <<<"; exit 1; }
[ -s $G/eco_cmds.tcl ] || { echo "no eco_cmds.tcl <<<"; exit 1; }
for f in $J/step_chip.sh $J/step_rcx.sh; do [ -s $f ] || { echo "missing $f <<<"; exit 1; }; done
if [ -s $K/4_cts_eco1.odb ]; then echo "   first ECO version already at $K/4_cts_eco1.odb, starting from it"; cp -p $K/4_cts_eco1.odb $S/4_cts.odb
else [ -s $S/4_cts.odb ] || { echo "missing $S/4_cts.odb <<<"; exit 1; }; cp -p $S/4_cts.odb $K/4_cts_eco1.odb; echo "   first ECO version saved to $K/4_cts_eco1.odb"; fi

echo "== 1) patch insertion + legalization  $(date +%H:%M)"
cat > $G/ecofix.tcl << TCL
set NADD [list {K[4].u_r/q[18]\$_DFF_P_/D} $N18 {K[4].u_r/q[156]\$_DFF_P_/D} $N156]
TCL
cat >> $G/ecofix.tcl << 'TCL'
puts "E10_START [clock seconds]"
set blk [ord::get_db_block]; set u [$blk getDbUnitsPerMicron]; set n0 [llength [$blk getInsts]]
proc pn {p} { if {[catch {set n [get_full_name $p]}]} { set n "?" }; return $n }
proc esc {s} { return [string map [list {[} {\[} {]} {\]}] $s] }
proc odbinst {name} { set b [ord::get_db_block]; foreach c [list $name [esc $name]] { set i [$b findInst $c]; if {$i ne "" && $i ne "NULL"} { return $i } }; return "" }
proc drv {pin} {
  # driver cell object of the net a pin is on (none / a port -> "")
  set net [get_nets -quiet -of_objects $pin]; if {$net eq ""} { return "" }
  foreach q [get_pins -quiet -of_objects $net] { if {[get_property $q direction] eq "output"} { return [get_cells -of_objects $q] } }
  return ""
}
proc inpin {cell} { foreach q [get_pins -quiet -of_objects $cell] { if {[get_property $q direction] eq "input"} { return $q } }; return "" }
proc xy {cell} { global u; set i [odbinst [pn $cell]]; if {$i eq ""} { return "" }; set b [$i getBBox]; return [list [format %.2f [expr {[$b xMin] / double($u)}]] [format %.2f [expr {[$b yMin] / double($u)}]]] }
proc ref {cell} { return [get_property $cell ref_name] }
set lc_hb [lindex [get_lib_cells */HB4xp67_ASAP7_75t_R] 0]; set lc_bf [lindex [get_lib_cells */BUFx5_ASAP7_75t_R] 0]
set nid 0; set nerr 0
# ---- hold: walk to the front of the HB chain and chain more at its input ----
foreach {ep n} $NADD {
  set p [lindex [get_pins -quiet $ep] 0]; if {$p eq ""} { puts "E10_ERR not found $ep"; incr nerr; continue }
  set added 0
  for {set k 0} {$k < $n} {incr k} {
    set cur $p; set first ""
    for {set g 0} {$g < 30} {incr g} { set c [drv $cur]; if {$c eq "" || ![string match HB* [ref $c]]} break; set first $c; set cur [inpin $c] }
    if {$first eq ""} { puts "E10_ERR $ep has no HB in front"; incr nerr; break }
    set a [inpin $first]; set loc [xy $first]; set net [get_nets -of_objects $a]
    incr nid
    if {[catch {insert_buffer -buffer_cell $lc_hb -net $net -load_pins $a -location $loc -buffer_name ecofix_h$nid} e]} { puts "E10_ERR $ep inserting #[expr {$k + 1}]: $e"; incr nerr; break }
    incr added
  }
  set cur $p; set nh 0; for {set g 0} {$g < 30} {incr g} { set c [drv $cur]; if {$c eq "" || ![string match HB* [ref $c]]} break; incr nh; set cur [inpin $c] }
  puts "E10_HOLD {$ep} added $added, now $nh HB chained in front"
}
# ---- slew: commands in eco_cmds following eco_slew -> find their previous stage (one stage back from that command's receiving pin) ----
set fh [open /gds/eco_cmds.tcl]; array set LOADOF {}; set CH {}
while {[gets $fh ln] >= 0} {
  if {[regexp {get_pins \{\{([^\}]+)\}\}\] -location \{[\d.]+ [\d.]+\} -buffer_name (eco_slew_\d+)} $ln -> ld nm]} { set LOADOF($nm) $ld }
  if {[regexp {get_pins (eco_slew_\d+)/A\] -location \{([\d.]+) ([\d.]+)\} -buffer_name (eco_slew_\d+)} $ln -> prev x y nm]} { lappend CH [list $prev $x $y $nm] }
}
close $fh
puts "E10_SLEWCHAIN [llength $CH]"
foreach c $CH {
  lassign $c prev x y nm
  if {![info exists LOADOF($prev)]} { puts "E10_ERR $nm: receiving pin of $prev not found"; incr nerr; continue }
  set p [lindex [get_pins -quiet $LOADOF($prev)] 0]; set b [expr {$p eq "" ? "" : [drv $p]}]
  if {$b eq "" || [ref $b] ne "BUFx5_ASAP7_75t_R" || [string first eco_slew [pn $b]] < 0} { puts "E10_ERR $nm: driver of $LOADOF($prev) is not an eco_slew BUFx5 ([expr {$b eq "" ? "none" : [pn $b]}])"; incr nerr; continue }
  set a [inpin $b]; set net [get_nets -of_objects $a]; incr nid
  if {[catch {insert_buffer -buffer_cell $lc_bf -net $net -load_pins $a -location [list $x $y] -buffer_name ecofix_s$nid} e]} { puts "E10_ERR $nm: $e"; incr nerr; continue }
  set b2 [drv $a]; puts "E10_SLEW $LOADOF($prev): [expr {$b2 eq "" ? "?" : [ref $b2]}] added in front of [pn $b] at $x $y"
}
puts "E10_ADDED [expr {[llength [$blk getInsts]] - $n0}] (cells $n0 -> [llength [$blk getInsts]]) errors $nerr"
if {$nerr > 0} { puts "E10_STOP errors present, odb not written"; exit 1 }
set t0 [clock seconds]
if {[catch {detailed_placement} e]} { puts "E10_STOP detailed_placement failed: $e"; exit 1 }
puts "E10_DPL [expr {[clock seconds] - $t0}] s"
write_db /gds/orfs/results/asap7/npu_chip/base/4_cts_fix.odb
puts "E10_WRITTEN"
if {[catch {check_placement -verbose} e]} { puts "E10_STOP check_placement failed: $e"; exit 1 }
puts "E10_CHKPL ok"
puts "E10_DONE [clock seconds]"
TCL
rm -f $S/4_cts_fix.odb
apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && echo 'source /gds/ecofix.tcl; exit' | $MK open_cts" > $G/ecofix.txt 2>&1
grep -aE "^E10_" $G/ecofix.txt | grep -v "^E10_START" | sed 's/^E10_/   /'
grep -a "Peak memory" $G/ecofix.txt | tail -1 | sed 's/^/   /'
if ! grep -aq "^E10_DONE" $G/ecofix.txt || [ ! -s $S/4_cts_fix.odb ]; then
  echo "!! patch not finished, last 30 lines:"; tail -30 $G/ecofix.txt | sed 's/^/      /'
  echo "   4_cts.odb is still the first ECO version <<<"; exit 1
fi

echo "== 2) swap files  $(date +%H:%M)"
mv $S/4_cts_fix.odb $S/4_cts.odb && echo "   4_cts.odb = first ECO version + patch"

echo "== 3) global routing + detailed routing (step_chip RESUME=grt DRY=6)  $(date +%H:%M)"
OUT=$G RESUME=grt DRY=6 CHIP_DIAG=1 GATE5=-300 ORFSVARS="$VARS" bash $J/step_chip.sh || { echo "step_chip stopped (see above); the original 5_2 is in $K <<<"; exit 1; }

echo "== 4) RCX  $(date +%H:%M)"
OUT=$G bash $J/step_rcx.sh || { echo "RCX not finished <<<"; exit 1; }
echo "== 5b (with patch) all done.  $(date)"
