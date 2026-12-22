#!/bin/bash
#SBATCH -J npu_bchk
#SBATCH -c 8
#SBATCH --mem=600G
#SBATCH -t 04:00:00
#SBATCH -o logs/npu/bchk_%j.txt
# memory (36906267 was killed): reading the odb takes about 100 GB + grt::have_routes loading the global-route result another +115 ~ 140 GB (same as during detailed routing); 250G is not enough -> 600G
# read-only verification before implementing plan B (glue_s2 changed to falling edge) (12-11): measured on chip3's 5_1_grt.odb (global-route parasitics)
#   1) sanity check: core 3 glue s2 -> core FF hold should = -927.2 (same as gate 5, showing the right parasitics are used)
#   2) SS setup slack of R_k (u_r) -> s2 per core (currently a full cycle).  After switching to the falling edge this segment has only half a cycle: new slack = current - 714.5
#   3) SS setup / FF hold of s2 -> core per core (prediction: setup - 714.5, hold + 714.5)
#   4) s2_osel -> u_loc readback gating (in the plan osel stays on the rising edge; only the current state is reported here)
#   5) positions of the R_k block and the s2 cells (farthest distance)
#   Changes no file, only reads the odb.
NPU=${NPU:-$HOME/npu}
source $NPU/npu_env.sh
SIF=$NPU/images/orfs.sif; NC=${SLURM_CPUS_PER_TASK:-8}; SCR=${SCR:-/scratch/$USER}
G=${OUT:-$SCR/chip3}
[ -s $G/orfs/results/asap7/npu_chip/base/5_1_grt.odb ] || { echo "no 5_1_grt.odb in $G <<<"; exit 1; }
cp -f $G/bchk.txt $G/bchk_prev.txt 2>/dev/null
echo "start $(date)  node $(hostname)  $G"
cat > $G/bchk.tcl << 'TCL'
set T 1429.0; set H [expr {$T / 2.0}]
proc wsc {dly c args} {
  set m none
  foreach p [find_timing_paths -path_delay $dly -corner $c -group_path_count 1 -endpoint_path_count 1 {*}$args] { set s [get_property $p slack]; if {$m eq "none" || $s < $m} { set m $s } }
  return $m
}
set blk [ord::get_db_block]; set u [$blk getDbUnitsPerMicron]
set CO {}; foreach i [$blk getInsts] { if {[[$i getMaster] getName] eq "npu_array"} { regexp {K\\?\[(\d+)\\?\]} [$i getName] -> k; set CORE($k) [get_cells [$i getName]]; lappend CO $k } }
array set R {}; array set S {}; array set O {}; array set L {}
foreach c [all_registers -cells] {
  set fn [get_full_name $c]
  if {![regexp {^K\\?\[(\d+)\\?\]\.(u_r|u_s2|u_loc)/} $fn -> k g]} continue
  switch $g {
    u_r   { lappend R($k) $c }
    u_s2  { lappend S($k) $c; if {[string match *s2_osel* $fn]} { lappend O($k) $c } }
    u_loc { if {[string match *l_rd* $fn]} { lappend L($k) $c } }
  }
}
# positions: scan instance names in the odb directly (names in the odb carry backslash escapes K\[0\], unlike get_full_name's K[0], so findInst cannot be used)
array set YS {}
foreach i [$blk getInsts] {
  if {[regexp {^K\\?\[(\d+)\\?\]\.(u_r|u_s2)/} [$i getName] -> k g]} { lappend YS($k,$g) [expr {double([lindex [$i getLocation] 1]) / $u}] }
}
proc yr {k g} { global YS; if {![info exists YS($k,$g)]} { return [list none none none] }
  set L [lsort -real $YS($k,$g)]; set s 0.0; foreach y $L { set s [expr {$s + $y}] }
  return [list [lindex $L 0] [lindex $L end] [expr {$s / [llength $L]}]] }
proc f {x} { if {$x eq "none" || $x eq ""} { return "    none" }; return [format "%8.1f" $x] }
puts "BCHK_PRE grouping (checked before loading the routing; stops within 1 minute on error): [llength $CO] cores"
foreach k [lsort -integer $CO] { puts "BCHK_PRE core $k: R [expr {[info exists R($k)] ? [llength $R($k)] : 0}]  s2 [expr {[info exists S($k)] ? [llength $S($k)] : 0}]  osel [expr {[info exists O($k)] ? [llength $O($k)] : 0}]  l_rd [expr {[info exists L($k)] ? [llength $L($k)] : 0}]  location R [lrange [yr $k u_r] 2 2]  s2 [lrange [yr $k u_s2] 0 1]" }
if {[llength $CO] != 8} { puts "BCHK_FAIL wrong core count <<<"; exit }
if {[catch {grt::have_routes} hr]} { set hr 0 }
puts "BCHK have_routes $hr"
if {!$hr} { puts "BCHK_FAIL no global-route result in the odb, global-route parasitics cannot be used"; exit }
estimate_parasitics -global_routing
set_propagated_clock [get_clocks clk]
puts "BCHK sanity: core 3 s2->core FF hold [wsc min bc -from $S(3) -to $CORE(3)] (gate 5 gave -927.2)"
puts "BCHK core r2s_setup_SS r2s_hold_FF | s2c_setup_SS s2c_hold_FF | osel_setup_SS | R_y_mean s2_y_range max_dy"
set mr2s none; set ms none; set mh none
foreach k [lsort -integer $CO] {
  if {[catch {
    foreach v {a b c d e} { set $v none }
    if {[info exists R($k)] && [info exists S($k)]} { set a [wsc max wc -from $R($k) -to $S($k)]; set b [wsc min bc -from $R($k) -to $S($k)] }
    if {[info exists S($k)]} { set c [wsc max wc -from $S($k) -to $CORE($k)]; set d [wsc min bc -from $S($k) -to $CORE($k)] }
    if {[info exists O($k)] && [info exists L($k)]} { set e [wsc max wc -from $O($k) -to $L($k)] }
    lassign [yr $k u_r] ra rb rm; lassign [yr $k u_s2] sa sb sm
    set dy [expr {($rm eq "none" || $sa eq "none") ? "none" : max(abs($sa - $rm), abs($sb - $rm))}]
    puts "BCHK $k [f $a] [f $b] | [f $c] [f $d] | [f $e] | [f $rm] [f $sa]~[f $sb] [f $dy] um   (counts R [llength [expr {[info exists R($k)] ? $R($k) : {}}]] s2 [llength [expr {[info exists S($k)] ? $S($k) : {}}]] osel [llength [expr {[info exists O($k)] ? $O($k) : {}}]])"
    foreach {v x} [list mr2s $a ms $c mh $d] { if {$x ne "none" && ([set $v] eq "none" || $x < [set $v])} { set $v $x } }
  } err]} { puts "BCHK $k error: $err" }
}
if {$mr2s eq "none" || $ms eq "none" || $mh eq "none"} { puts "BCHK_PRED missing numbers, no prediction <<<" } else {
puts [format "BCHK_PRED after switching to the falling edge (half-cycle shift only): R->s2 setup %.1f  s2->core setup %.1f  hold %.1f" [expr {$mr2s - $H}] [expr {$ms - $H}] [expr {$mh + $H}]]
# add n more glue delay stages (per stage under global-route parasitics SS 51.0 / FF 32.7 ps): setup - 51n, hold + 32.7n, solve for both sides equal
set n [expr {(($ms - $H) - ($mh + $H)) / (51.0 + 32.7)}]
puts [format "BCHK_PRED balance: %.1f more glue stages -> s2->core setup / hold about %.1f / %.1f" $n [expr {$ms - $H - 51.0 * $n}] [expr {$mh + $H + 32.7 * $n}]]
}
puts "BCHK_WORST_R2S"
catch {report_checks -path_delay max -corner wc -from $R(3) -to $S(3) -format full_clock_expanded -digits 1}
catch {report_checks -path_delay max -corner wc -from $R(0) -to $S(0) -digits 1 -fields {cap slew input_pins}}
puts "BCHK_END"
TCL
apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; } && echo 'source /gds/bchk.tcl; exit' | make -C flow DESIGN_CONFIG=/gds/config.mk WORK_HOME=/gds/orfs NUM_CORES=$NC open_grt" > $G/bchk.txt 2>&1
# if the target name open_grt is not accepted, retry with the file-name form
grep -aq "No rule to make target" $G/bchk.txt && { echo "   open_grt did not reach the script, using open_5_1_grt.odb instead"; tail -5 $G/bchk.txt | sed 's/^/      /'
  apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; } && echo 'source /gds/bchk.tcl; exit' | make -C flow DESIGN_CONFIG=/gds/config.mk WORK_HOME=/gds/orfs NUM_CORES=$NC open_5_1_grt.odb" > $G/bchk.txt 2>&1; }
grep -a "ODB_FILE\|open.tcl" $G/bchk.txt | head -2 | sed 's/^/   /'
grep -a "^BCHK" $G/bchk.txt | grep -v "_WORST\|_END"
grep -a "Error\|ERROR\|invalid\|can't" $G/bchk.txt | head -5
grep -aq "^BCHK_END" $G/bchk.txt && echo "BCHK done (details: $G/bchk.txt)" || { echo "BCHK did not finish <<<"; tail -20 $G/bchk.txt; }
echo "end $(date)"
