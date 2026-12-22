#!/bin/bash
#SBATCH -J npu_meas
#SBATCH -p day
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 1:00:00
#SBATCH -o logs/npu/meas_%j.txt
# 12-10 measurement (step 1 of the user-confirmed plan): on 4_cts.odb (36757018) measure the real delay / distance of long top-level wires, to decide how many pipeline stages (P) the broadcast needs.
#   The worst path of each group printed point by point: cell, coordinates (um), arrival at that point (ps); summary: straight-line distance start -> end, Manhattan length along the path, data delay, delay per mm.
#   Groups: s1 -> each core's s2_k (SS setup), s1_oblk -> o_rdata, core -> k_busy_q / k_done_q. Read-only, writes nothing back.
NPU=${NPU:-$HOME/npu}   # (36775855: no $NPU in the job environment; same form as step_chip.sh)
source $NPU/npu_env.sh
SIF=$NPU/images/orfs.sif; SCR=${SCR:-/scratch/$USER}; G=${OUT:-$SCR/chip1}
ORFS0="cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; }"
MK="make -C flow DESIGN_CONFIG=/gds/config.mk WORK_HOME=/gds/orfs NUM_CORES=4"
[ -s $G/orfs/results/asap7/npu_chip/base/4_cts.odb ] || { echo "no 4_cts.odb <<<"; exit 1; }
cat > $G/meas.tcl << 'TCL'
estimate_parasitics -placement
set_propagated_clock [get_clocks clk]
set blk [ord::get_db_block]; set u [expr {double([[[ord::get_db] getTech] getDbUnitsPerMicron])}]
proc loc {pin} {
  set c [get_cells -of_objects $pin]
  if {$c eq ""} { return "" }
  set i ""
  catch {set i [sta::sta_to_db_inst $c]}
  if {$i eq "" || $i eq "NULL"} { set i [$::blk findInst [get_full_name $c]] }
  if {$i eq "" || $i eq "NULL"} { return "" }
  set b [$i getBBox]
  return [list [expr {([$b xMin] + [$b xMax]) / 2.0 / $::u}] [expr {([$b yMin] + [$b yMax]) / 2.0 / $::u}] [[$i getMaster] getName]]
}
proc meas {tag corner from to} {
  set ps [find_timing_paths -path_delay max -corner $corner -from $from -to $to -group_path_count 1 -endpoint_path_count 1]
  if {[llength $ps] == 0} { puts "MEAS $tag no path"; return }
  set p [lindex $ps 0]
  if {[catch {set pts [get_property $p points]} e]} { puts "MEAS $tag cannot get path points: $e"; return }
  set px ""; set py ""; set man 0.0; set n 0; set t0 ""; set t1 ""; set x0 ""; set y0 ""; set nbuf 0
  foreach pt $pts {
    set pin [get_property $pt pin]; set at [get_property $pt arrival]
    set L [loc $pin]; if {$L eq ""} continue
    lassign $L x y m
    if {$t0 eq ""} { set t0 $at; set x0 $x; set y0 $y }
    if {$px ne ""} { set man [expr {$man + abs($x - $px) + abs($y - $py)}] }
    set px $x; set py $y; set t1 $at; incr n
    if {[string match "*BUF*" $m]} { incr nbuf }
    puts [format "PT %s %-50s %-24s %8.1f %8.1f %9.1f" $tag [get_full_name $pin] $m $x $y $at]
  }
  set d [expr {abs($px - $x0) + abs($py - $y0)}]
  set dt [expr {$t1 - $t0}]
  puts [format "MEAS %s %s slack %.1f ps | start (%.0f, %.0f) end (%.0f, %.0f) straight-line (Manhattan) %.0f um, along path %.0f um | data delay %.0f ps, buffers %d | %.0f ps/mm (straight-line) %.0f ps/mm (along path)" \
    $tag $corner [get_property $p slack] $x0 $y0 $px $py $d $man $dt $nbuf [expr {$d > 0 ? $dt / $d * 1000 : 0}] [expr {$man > 0 ? $dt / $man * 1000 : 0}]]
}
set S1 {}; array set S2 {}; set KQ {}; set OR {}
foreach c [all_registers -cells] {
  set fn [get_full_name $c]
  if {[regexp {^s1_} $fn]} { lappend S1 $c } elseif {[regexp {K\\?\[(\d+)\\?\]\.u_s2} $fn -> k]} { lappend S2($k) $c } elseif {[regexp {^k_(busy|done)_q} $fn]} { lappend KQ $c } elseif {[regexp {^o_rdata} $fn]} { lappend OR $c }
}
puts "GROUPS s1 [llength $S1] k_q [llength $KQ] o_rdata [llength $OR] s2 [lmap k [lsort -integer [array names S2]] {llength $S2($k)}]"
foreach k [lsort -integer [array names S2]] { meas "s1-s2_$k" wc $S1 $S2($k) }
meas "s1-ordata" wc $S1 $OR
set CO {}; foreach i [$blk getInsts] { if {[[$i getMaster] getName] eq "npu_array"} { lappend CO [get_cells [$i getName]] } }
meas "core-kq" wc $CO $KQ
meas "core-ordata" wc $CO $OR
# the same quantities at the FF (bc) corner, only s1 -> s2_0 / s2_7 (the two farthest)
foreach k {0 7} { if {[info exists S2($k)]} { meas "s1-s2_${k}_bc" bc $S1 $S2($k) } }
puts "MEAS_DONE"
TCL
echo "start $(date)  $(hostname)  $G/orfs/results/asap7/npu_chip/base/4_cts.odb"
apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && echo 'source /gds/meas.tcl; exit' | $MK open_cts" > $G/meas.txt 2>&1
grep -a "^GROUPS\|^MEAS\|Error\|ERROR" $G/meas.txt | sed 's/^/   /'
grep -aq "^MEAS_DONE" $G/meas.txt && echo "   done (point by point: grep '^PT' $G/meas.txt)" || { echo "   did not finish <<<"; tail -20 $G/meas.txt | sed 's/^/      /'; }
echo "end $(date)"
