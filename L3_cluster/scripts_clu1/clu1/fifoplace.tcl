# 2-tile: before global placement (PRE_GLOBAL_PLACE_TCL) the cluster-head read-request FIFO is fixed in a small area below tile0 (FIFO_X0 ~ FIFO_X1 um, filled row by row upward from FIFO_Y0, 50% density).
#   pair1_full24 diagnosis: the FIFO / counters were pulled both ways by the mr pins on tile0's bottom edge and the cl_mr_* ports on the left, spreading over the bottom channel x 50 ~ 502 (fcnt reaching y 245),
#   tile0 -> cluster head setup -2802, cl_mr_ready -> fcnt -3978 (SS). Flip-flops fixed here: names containing .fq[ / .fcnt[ / .fwp[ / .frp[ / .k_cr$,
#   plus flip-flops within 3 levels of combinational logic back from the cl_mr_* output ports (the ones feeding the ports directly; some have no name). The ports themselves are moved by io_pins.tcl to the bottom edge facing this area.
#   Prints "FIFOPLACE ...".
global blk
set blk [ord::get_db_block]
proc fifo_run {} {
  global blk
  set u [expr {double([[[ord::get_db] getTech] getDbUnitsPerMicron])}]
  set X0 [expr {int($::env(FIFO_X0) * $u)}]; set X1 [expr {int($::env(FIFO_X1) * $u)}]; set Y0 [expr {int($::env(FIFO_Y0) * $u)}]
  set F {}
  foreach i [$blk getInsts] {
    set n [$i getName]
    if {![regexp {DFF} [[$i getMaster] getName]]} continue
    if {[regexp {\.(fq|fcnt|fwp|frp)\\?\[} $n] || [regexp {\.k_cr\$} $n]} { lappend F $i }
  }
  set nname [llength $F]
  # 3 levels back from the cl_mr_* output ports
  array set seen {}; foreach i $F { set seen([$i getName]) 1 }
  set nport 0
  foreach t [$blk getBTerms] {
    if {![string match "cl_mr_*" [$t getName]] || [$t getIoType] ne "OUTPUT"} continue
    set front [list [$t getNet]]
    for {set lv 0} {$lv < 3} {incr lv} {
      set nxt {}
      foreach net $front {
        if {$net eq "NULL" || $net eq ""} continue
        foreach it [$net getITerms] {
          if {![$it isOutputSignal]} continue
          set i [$it getInst]; set nm [$i getName]
          if {[regexp {DFF} [[$i getMaster] getName]]} { if {![info exists seen($nm)]} { set seen($nm) 1; lappend F $i; incr nport } ; continue }
          foreach ii [$i getITerms] { if {[$ii isInputSignal]} { lappend nxt [$ii getNet] } }
        }
      }
      set front $nxt
    }
  }
  # layout: rows upward from Y0; within X0 ~ X1 in each row, one flip-flop width left empty after each flip-flop (50%)
  set rows {}
  foreach r [$blk getRows] { lassign [$r getOrigin] rx ry; if {$ry >= $Y0} { lappend rows [list $ry $rx [[$r getSite] getWidth] [$r getOrient]] } }
  set rows [lsort -integer -index 0 $rows]
  # pair6: avoid already placed cells (tapcells are placed during floorplan, LOCKED). pair5 did not: 10 fq flip-flops sat on the tapcell at x 326.376,
  #   and check_placement reported overlap / spacing during 5_3 fill (DPL-0005 / DPL-0011). Here each row first collects the occupied intervals and keeps 2 sites clear on each side.
  array set BLK {}
  foreach i [$blk getInsts] {
    if {[[$i getMaster] isBlock] || [$i getPlacementStatus] in {NONE UNPLACED}} continue
    set b [$i getBBox]; if {[$b xMax] < $X0 || [$b xMin] > $X1} continue
    lappend BLK([$b yMin]) [list [$b xMin] [$b xMax]]
  }
  set k 0; set ri 0; set ymax $Y0; set nskip 0
  while {$k < [llength $F] && $ri < [llength $rows]} {
    lassign [lindex $rows $ri] ry rx sw ro
    set bl [expr {[info exists BLK($ry)] ? $BLK($ry) : {}}]
    set x $X0
    while {$k < [llength $F]} {
      set i [lindex $F $k]; set w [[$i getMaster] getWidth]
      set xs [expr {$rx + (($x - $rx + $sw - 1) / $sw) * $sw}]
      if {$xs + $w > $X1} break
      set hit ""
      foreach iv $bl { lassign $iv a b; if {$xs < $b + 2 * $sw && $xs + $w > $a - 2 * $sw} { set hit $b; break } }
      if {$hit ne ""} { set x [expr {$hit + 2 * $sw}]; incr nskip; continue }
      $i setOrient $ro; $i setLocation $xs $ry; $i setPlacementStatus FIRM
      set ymax $ry; incr k; set x [expr {$xs + 2 * $w}]
    }
    incr ri
  }
  puts "FIFOPLACE fixed $k / [llength $F] flip-flops (by name $nname, back from ports $nport; avoided placed cells $nskip times) at x [expr {$X0 / $u}] ~ [expr {$X1 / $u}], y [expr {$Y0 / $u}] ~ [format %.1f [expr {$ymax / $u}]] um"
}
fifo_run
