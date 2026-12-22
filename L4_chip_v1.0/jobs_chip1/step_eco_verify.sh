#!/bin/bash
# step_eco_verify.sh -- read-only: opens the post-ECO 4_cts.odb and checks what each command in eco_cmds.tcl actually inserted
#   (the 37430744 replay of 1087 commands reported no errors, cells +1080, but only 154 names start with eco_ -> suspected hierarchy prefixes in the names)
#   1) cells with eco_ in the name: total / with prefix / without prefix / by type (HB4 / BUFx5)
#   2) the 22 hold endpoints: walking back from the endpoint, how many HB4 are chained in front (at most 12 levels)
#   3) repeaters: for the receiver pin of each eco_slew command, is its driver a BUFx5, and how far from the intended location
#   Writes no design files (only $G/ecoverify.*); can run alongside a routing job in progress
NPU=${NPU:-$HOME/npu}; SIF=$NPU/images/orfs.sif; SCR=${SCR:-/scratch/$USER}
G=${OUT:-$SCR/chip4}; NC=${SLURM_CPUS_PER_TASK:-4}
ORFS0="cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; }"
MK="make -C flow DESIGN_CONFIG=/gds/config.mk WORK_HOME=/gds/orfs NUM_CORES=$NC"
S=$G/orfs/results/asap7/npu_chip/base
echo "== ECO check (read-only)  $(date)  node $(hostname)"
[ -s $G/eco_cmds.tcl ] && [ -s $S/4_cts.odb ] || { echo "no eco_cmds.tcl or 4_cts.odb <<<"; exit 1; }
echo "   4_cts.odb $(date -r $S/4_cts.odb +%m-%d_%H:%M) $(du -h $S/4_cts.odb | cut -f1) (should be the ECO version, around 12-16 21:59)"

cat > $G/ecoverify.tcl << 'TCL'
puts "E9_START [clock seconds]"
set blk [ord::get_db_block]; set u [$blk getDbUnitsPerMicron]
array set M {}; set top 0; set hier 0; set samp {}
foreach i [$blk getInsts] {
  set n [$i getName]
  if {[string first "eco_" $n] < 0} continue
  set mn [[$i getMaster] getName]; if {[info exists M($mn)]} { incr M($mn) } else { set M($mn) 1 }
  if {[string match eco_* $n]} { incr top } else { incr hier; if {[llength $samp] < 6} { lappend samp $n } }
}
puts "E9_ECO total [expr {$top + $hier}] without prefix $top with prefix $hier"
foreach m [array names M] { puts "E9_MASTER $m $M($m)" }
foreach s $samp { puts "E9_SAMPLE {$s}" }
foreach m {HB4xp67_ASAP7_75t_R BUFx5_ASAP7_75t_R} { set n 0; foreach i [$blk getInsts] { if {[[$i getMaster] getName] eq $m} { incr n } }; puts "E9_ALLMASTER $m $n" }

proc pn {p} { if {[catch {set n [get_full_name $p]}]} { set n "?" }; return $n }
proc drvcell {pin} {
  # driver cell of the net a pin is on (name / type); returns "" if none
  set net [get_nets -quiet -of_objects $pin]; if {$net eq ""} { return "" }
  foreach q [get_pins -quiet -of_objects $net] { if {[get_property $q direction] eq "output"} { set c [get_cells -of_objects $q]; return [list [pn $c] [get_property $c ref_name]] } }
  return [list port -]
}
# 2) hold endpoints: endpoint names taken from the first eco_hold command in eco_cmds (its receiving pin is the endpoint)
set fh [open /gds/eco_cmds.tcl]; set EPS {}; set SL {}
while {[gets $fh ln] >= 0} {
  if {[regexp {get_pins \{\{([^\}]+)\}\}\] -location \{([\d.]+) ([\d.]+)\} -buffer_name (eco_hold_\d+)} $ln -> ep x y nm]} { lappend EPS $ep }
  if {[regexp {get_pins \{\{([^\}]+)\}\}\] -location \{([\d.]+) ([\d.]+)\} -buffer_name (eco_slew_\d+)} $ln -> ld x y nm]} { lappend SL [list $ld $x $y $nm] }
}
close $fh
puts "E9_EPS [llength $EPS] SLEWCMDS [llength $SL]"
foreach ep $EPS {
  set p [lindex [get_pins -quiet $ep] 0]
  if {$p eq ""} { puts "E9_HOLD {$ep} pin not found"; continue }
  set chain {}; set cur $p; set nh 0
  for {set k 0} {$k < 12} {incr k} {
    set d [drvcell $cur]; if {$d eq "" || [lindex $d 0] eq "port"} break
    lassign $d cn ref; lappend chain "$ref"
    if {![string match HB* $ref]} break
    incr nh; set cur [lindex [get_pins -quiet "$cn/A"] 0]; if {$cur eq ""} break
  }
  puts "E9_HOLD {$ep} $nh HB chained in front | [join $chain { <- }]"
}
# 3) repeaters
set ok 0; set bad 0; set mv {}
foreach s $SL {
  lassign $s ld x y nm
  set p [lindex [get_pins -quiet $ld] 0]; if {$p eq ""} { incr bad; continue }
  set d [drvcell $p]
  if {$d eq "" || [lindex $d 1] ne "BUFx5_ASAP7_75t_R" || [string first eco_slew [lindex $d 0]] < 0} { incr bad; if {$bad <= 8} { puts "E9_SLEWBAD {$ld} driver $d" }; continue }
  incr ok
  set i [$blk findInst [lindex $d 0]]
  if {$i eq "" || $i eq "NULL"} { set i [$blk findInst [string map [list {[} {\[} {]} {\]}] [lindex $d 0]]] }
  if {$i ne "" && $i ne "NULL"} { set b [$i getBBox]; lappend mv [expr {abs([$b xMin] / double($u) - $x) + abs([$b yMin] / double($u) - $y)}] }
}
puts "E9_SLEW driver is an eco_slew BUFx5: $ok, not: $bad"
if {[llength $mv]} { set mv [lsort -real $mv]; puts [format "E9_SLEWMOVE %d, distance from the requested position median %.1f um, max %.1f um" [llength $mv] [lindex $mv [expr {[llength $mv] / 2}]] [lindex $mv end]] }
puts "E9_DONE [clock seconds]"
TCL

apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && echo 'source /gds/ecoverify.tcl; exit' | $MK open_cts" > $G/ecoverify.txt 2>&1
grep -aE "^E9_" $G/ecoverify.txt | grep -v E9_START | sed 's/^E9_/   /'
grep -a "Peak memory" $G/ecoverify.txt | tail -1 | sed 's/^/   /'
grep -aq "^E9_DONE" $G/ecoverify.txt || { echo "!! not finished, last 25 lines:"; tail -25 $G/ecoverify.txt | sed 's/^/      /'; }
echo "== check done (read-only).  $(date)"
