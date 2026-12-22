# tile v9b: before CTS (PRE_CTS_TCL) the whole clock trunk is built by hand, all along the bottom channel; CTS builds trees only under the leaf nets clk_L / clk_R (CTS_ARGS -clk_nets).
#   v9 diagnosis (diag13): CTS put the root of the ctrunk_n0 subtree at the center of the top channel; the trunk crossed the hard block from below and back again, and the wire buffers that repair_clock_nets inserted along the straight line
#     were moved away (input transition 1.3 ns); ~1.7 ns of the register clock latency is these long segments; also CTS chained 7 delay buffers at the root to match the hard-block insertion delay.
#   Structure: clk pin -> ctrunk_p (between the clk pin and the center of the bottom channel) -> [TDLY stages of BUFx4, shared by all registers] -> ctrunk_0 (center of the bottom channel)
#           -> left: ctrunk_l1 -> ctrunk_l2 -> ctrunk_L (bottom-left corner) -> clk_L (left channel + the few top-edge registers whose x is in the left half)
#           -> right: ctrunk_r1 -> ctrunk_r2 -> ctrunk_R (bottom-right corner) -> clk_R
#     Bottom-channel registers are assigned to left / right by x (smoke14: a separate branch clk_B was ~450 ps earlier than left/right at SS, with much shorter wires; assigned to left / right the structure is uniform).
#     The hard block's clk stays on the clk net (mdly.tcl can chain MDN more stages).
#     Trunk wires are not dont_touch: in smoke14 with it set, CTS's repair_clock_nets stopped with RSZ-3006 on ctrunk_l2_n.
#     The trunk runs straight inside the bottom channel, so any buffers repair_clock_nets inserts are also in the bottom channel.
#   Top-channel registers: v9b's chainplace already moved the registers driving the hard block's top-edge pins to the top corners of the left / right channels; the rest are assigned to left / right by x.
#   Prints "CLKTRUNK L <n> R <n> ...".
proc clktrunk_run {} {
  set TDLY 0                                               ;# changed with sed by step_tile_h.sh
  set db [ord::get_db]; set blk [ord::get_db_block]
  set u [expr double([[$db getTech] getDbUnitsPerMicron])]
  set die [$blk getDieArea]; set W [expr [$die xMax] - [$die xMin]]; set H [expr [$die yMax] - [$die yMin]]
  set mB [$db findMaster BUFx24_ASAP7_75t_R]; set mD [$db findMaster BUFx4_ASAP7_75t_R]
  if {$mB eq "NULL" || $mD eq "NULL"} { puts "CLKTRUNK_FAIL BUFx24 / BUFx4 not found"; return }
  set clk [[$blk findBTerm clk] getNet]
  set yB [expr int([$die yMin] + 15.0 * $u)]; set xC [expr int([$die xMin] + $W / 2)]
  set xL [expr int([$die xMin] + 15.0 * $u)]; set xR [expr int([$die xMax] - 15.0 * $u)]
  set dy [expr int(0.27 * $u)]
  proc mk {blk m name x y} { set i [odb::dbInst_create $blk $m $name]; $i setLocation $x $y; $i setPlacementStatus PLACED; return $i }
  proc mknet {blk name} { set n [odb::dbNet_create $blk $name]; $n setSigType CLOCK; return $n }
  proc pin {i name} { foreach it [$i getITerms] { if {[[$it getMTerm] getName] eq $name} { return $it } }; return "" }
  proc stage {blk m name x y src DT} {
    upvar $DT dt
    set i [mk $blk $m $name $x $y]; [pin $i A] connect $src
    set n [mknet $blk "${name}_n"]; [pin $i Y] connect $n; lappend dt $n; return $n
  }
  # register clock pins grouped by channel; top-channel ones assigned to left / right by x
  set mb [[$blk findInst u] getBBox]
  set L {}; set R {}; set nT 0; set nB 0
  foreach it [$clk getITerms] {
    set i [$it getInst]
    if {![regexp {DFF} [[$i getMaster] getName]]} continue
    set b [$i getBBox]; set x [expr ([$b xMin] + [$b xMax]) / 2]; set y [expr ([$b yMin] + [$b yMax]) / 2]
    if {$x < [$mb xMin]} { lappend L $it } elseif {$x > [$mb xMax]} { lappend R $it } else {
      if {$y < [$mb yMin]} { incr nB } else { incr nT }; if {$x < $xC} { lappend L $it } else { lappend R $it } }
  }
  set DT {}
  set cb [[lindex [[$blk findBTerm clk] getBPins] 0] getBBox]; set px [expr ([$cb xMin] + [$cb xMax]) / 2]
  # clk pin -> ctrunk_p -> delay chain -> ctrunk_0 (center of the bottom channel)
  set src [stage $blk $mB ctrunk_p [expr ($px + $xC) / 2] [expr $yB + 2 * $dy] $clk DT]
  for {set k 0} {$k < $TDLY} {incr k} {
    set src [stage $blk $mD "ctrunk_d$k" [expr $xC - int(6.0 * $u) + ($k % 20) * int(0.6 * $u)] [expr $yB + (4 + 2 * ($k / 20)) * $dy] $src DT]
  }
  set n0 [stage $blk $mB ctrunk_0 $xC $yB $src DT]
  # three branches, each 3 stages of BUFx24
  set D [expr $xC - $xL]
  set nl [stage $blk $mB ctrunk_l1 [expr $xC - $D / 3] $yB $n0 DT]; set nl [stage $blk $mB ctrunk_l2 [expr $xC - 2 * $D / 3] $yB $nl DT]
  set nr [stage $blk $mB ctrunk_r1 [expr $xC + $D / 3] $yB $n0 DT]; set nr [stage $blk $mB ctrunk_r2 [expr $xC + 2 * $D / 3] $yB $nr DT]
  foreach {side x src lst} [list L $xL $nl $L R $xR $nr $R] {
    set b [mk $blk $mB "ctrunk_$side" $x $yB]; [pin $b A] connect $src
    set n [mknet $blk "clk_$side"]; [pin $b Y] connect $n
    foreach it $lst { $it disconnect; $it connect $n }
  }
  puts "CLKTRUNK L [llength $L] R [llength $R] (of which bottom channel $nB / top channel $nT assigned by x) delay chain $TDLY stages; root ([expr $xC / $u], [expr $yB / $u]) um; trunk [llength $DT] segments"
}
clktrunk_run
