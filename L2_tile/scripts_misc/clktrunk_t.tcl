# tile h4 / h5 / h6 (h5: four groups; h6: root next to the clk pin, left/right trunks at the two ends of the root-side channel): before CTS (PRE_CTS_TCL) a clock trunk is built by hand, then TritonCTS builds a subtree in each channel.
#   h3: chain registers already fixed in the left/right channels, skew still 1.6 ns (h2 1.7 ns) -> not a register-distribution problem. Inference: the clock tree root is set at the center of all endpoints,
#     the center is in the middle of the hard block (no buffers allowed), so it is moved to one channel and the other side must cross the whole hard block -> left/right asymmetric.
#   Industry (clocks around macros): plan a symmetric clock trunk in the channels. Here: clk pin (center of the top edge) -> [TDLY delay stages] -> root buffer (center of the top channel)
#     -> left / right trunk buffers (left/right corners of the top channel, equally far from the root) -> one clock net each for the left / right half registers (clk_L / clk_R), CTS builds each subtree.
#     The hard block's clk stays on the original clk net (CTS balances it as before using the hard block's internal latency in the .lib).
#   Prints "CLKTRUNK L <n> R <n>".
proc clktrunk_run {} {
  set TDLY 0                                               ;# changed with sed by step_tile_h.sh
  set db [ord::get_db]; set blk [ord::get_db_block]
  set u [expr double([[$db getTech] getDbUnitsPerMicron])]
  set die [$blk getDieArea]; set W [expr [$die xMax] - [$die xMin]]; set H [expr [$die yMax] - [$die yMin]]
  set mB [$db findMaster BUFx24_ASAP7_75t_R]; set mD [$db findMaster BUFx4_ASAP7_75t_R]
  if {$mB eq "NULL" || $mD eq "NULL"} { puts "CLKTRUNK_FAIL BUFx24 / BUFx4 not found"; return }
  set clk [[$blk findBTerm clk] getNet]
  set yT [expr int([$die yMax] - 15.0 * $u)]; set xC [expr int([$die xMin] + $W / 2)]
  set xL [expr int([$die xMin] + 15.0 * $u)]; set xR [expr int([$die xMax] - 15.0 * $u)]
  proc mk {blk m name x y} { set i [odb::dbInst_create $blk $m $name]; $i setLocation $x $y; $i setPlacementStatus PLACED; return $i }
  proc mknet {blk name} { set n [odb::dbNet_create $blk $name]; $n setSigType CLOCK; return $n }
  proc pin {i name} { foreach it [$i getITerms] { if {[[$it getMTerm] getName] eq $name} { return $it } }; return "" }
  # first record the register clock pins to be moved (the hard block's clk is not touched). h5: four groups by channel (h4 split by left/right halves; registers in the top channel were ~0.9 ns late:
  #   one group had endpoints in both the left and top channels, and the subtree center fell into the hard block again)
  set mb [[$blk findInst u] getBBox]
  set L {}; set R {}; set T {}; set B {}
  foreach it [$clk getITerms] {
    set i [$it getInst]
    if {![regexp {DFF} [[$i getMaster] getName]]} continue
    set b [$i getBBox]; set x [expr ([$b xMin] + [$b xMax]) / 2]; set y [expr ([$b yMin] + [$b yMax]) / 2]
    if {$x < [$mb xMin]} { lappend L $it } elseif {$x > [$mb xMax]} { lappend R $it } elseif {$y > [$mb yMax]} { lappend T $it } else { lappend B $it }
  }
  set yB [expr int([$die yMin] + 15.0 * $u)]
  # h6: root placed in the channel next to the clk pin (bottom channel if the clk pin is on the bottom edge, top channel if on top); left / right trunks at the two ends of the root-side channel
  set cb [[lindex [[$blk findBTerm clk] getBPins] 0] getBBox]; set px [expr ([$cb xMin] + [$cb xMax]) / 2]; set py [expr ([$cb yMin] + [$cb yMax]) / 2]
  if {$py < [$die yMin] + $H / 2} { set yR $yB } else { set yR $yT }
  set xRoot [expr {$px < $xL ? $xL : ($px > $xR ? $xR : $px)}]
  # delay chain + root buffer
  set src $clk
  for {set k 0} {$k < $TDLY} {incr k} {
    set d [mk $blk $mD "ctrunk_d$k" $xRoot [expr {$yR == $yB ? $yR + $k * int(0.27 * $u) : $yR - $k * int(0.27 * $u)}]]
    [pin $d A] connect $src; set n [mknet $blk "ctrunk_dn$k"]; [pin $d Y] connect $n; set src $n
  }
  set r0 [mk $blk $mB ctrunk_0 $xRoot $yR]; [pin $r0 A] connect $src
  set n0 [mknet $blk ctrunk_n0]; [pin $r0 Y] connect $n0
  foreach {side x y lst} [list L $xL $yR $L R $xR $yR $R T $xC $yT $T B $xC $yB $B] {
    if {[llength $lst] == 0} continue
    set b [mk $blk $mB "ctrunk_$side" $x $y]; [pin $b A] connect $n0
    set n [mknet $blk "clk_$side"]; [pin $b Y] connect $n
    foreach it $lst { $it disconnect; $it connect $n }
  }
  puts "CLKTRUNK L [llength $L] R [llength $R] T [llength $T] B [llength $B] (delay chain $TDLY stages; root ([expr $xRoot / $u], [expr $yR / $u]), left/right trunk x = [expr $xL / $u] / [expr $xR / $u] um)"
}
clktrunk_run
