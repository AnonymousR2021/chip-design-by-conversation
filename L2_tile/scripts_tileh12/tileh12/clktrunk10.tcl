# tile v10: clock trunk changed from 2 branches (clk_L / clk_R) to 4 (clk_L / clk_R / clk_B / clk_T), each serving one straight channel.
#   tilev10 DRY=2 (v9b clktrunk + cp10 placement): 2641 registers in the top / bottom channel bands were assigned to left / right by x; the left branch carried 5737, spreading from the left channel
#     to the middle of the top / bottom channel bands (L shape); skew SS 1178 / FF 1338 ps (earliest u_dl 861, latest u_dm in the middle of the channel band 2040 SS),
#     u_dq -> u_dm hold -188 (u_dm clock 394 ps late), clkbuf_leaf_*_clk_L input transition 442 ps.
#   Structure: clk pin -> ctrunk_p -> [TDLY stages of BUFx4, shared] -> ctrunk_0 (center of the bottom channel, root)
#     -> B: [PADB extra stages of BUFx4] -> ctrunk_B (bottom channel band, median x of the bottom registers) -> clk_B
#     -> L: one BUFx24 stage every STEP um along the bottom channel to the bottom-left corner -> [PADL extra] -> ctrunk_L -> clk_L (left channel)
#     -> R: same to the bottom-right corner -> [PADR extra] -> ctrunk_R -> clk_R (right channel)
#     -> T: along the bottom channel to the bottom-left corner -> up the left channel -> along the top channel band to (median x of the top registers) -> [PADT extra] -> ctrunk_T -> clk_T
#   Registers by position: x < hard-block left edge -> L; x > hard-block right edge -> R; otherwise y < hard-block bottom edge -> B, else T.
#   Extra stages read from environment variables CKPADB / CKPADL / CKPADR / CKPADT (default 0), set from the per-branch delay measured in smoke26. Trunk wires are not dont_touch (smoke14).
#   Prints "CLKTRUNK10 ...".
proc clktrunk_run {} {
  set TDLY 0                                               ;# changed with sed by step_tile_h.sh
  set db [ord::get_db]; set blk [ord::get_db_block]
  set u [expr {double([[$db getTech] getDbUnitsPerMicron])}]
  set die [$blk getDieArea]; set W [expr {[$die xMax] - [$die xMin]}]
  set mB [$db findMaster BUFx24_ASAP7_75t_R]; set mD [$db findMaster BUFx4_ASAP7_75t_R]
  if {$mB eq "NULL" || $mD eq "NULL"} { puts "CLKTRUNK_FAIL BUFx24 / BUFx4 not found"; return }
  set clk [[$blk findBTerm clk] getNet]
  set mb [[$blk findInst u] getBBox]
  set yB [expr {int([$mb yMin] / 2)}]; set yT [expr {int(([$mb yMax] + [$die yMax]) / 2)}]
  set xL [expr {int([$mb xMin] / 2)}]; set xR [expr {int(([$mb xMax] + [$die xMax]) / 2)}]
  set xC [expr {int([$die xMin] + $W / 2)}]
  set dy [expr {int(0.27 * $u)}]
  set STEP [expr {int(((([info exists ::env(CKSTEP)]) ? $::env(CKSTEP) : 133)) * $u)}]
  foreach k {B L R T} { set PAD($k) [expr {[info exists ::env(CKPAD$k)] ? $::env(CKPAD$k) : 0}] }
  proc mk {blk m name x y} { set i [odb::dbInst_create $blk $m $name]; $i setLocation $x $y; $i setPlacementStatus PLACED; return $i }
  proc pin {i name} { foreach it [$i getITerms] { if {[[$it getMTerm] getName] eq $name} { return $it } }; return "" }
  proc stage {blk m name x y src} {
    set i [mk $blk $m $name $x $y]; [pin $i A] connect $src
    set n [odb::dbNet_create $blk "${name}_n"]; $n setSigType CLOCK; [pin $i Y] connect $n; return $n
  }
  # one stage every STEP along the polyline (excluding the end point; the end point gets the extra stages + leaf driver)
  proc walk {blk m pfx pts src STEP} {
    set n $src; set k 0; set carry 0
    for {set j 0} {$j < [llength $pts] - 1} {incr j} {
      lassign [lindex $pts $j] x0 y0; lassign [lindex $pts [expr {$j + 1}]] x1 y1
      set L [expr {abs($x1 - $x0) + abs($y1 - $y0)}]; if {$L == 0} continue
      set d [expr {$STEP - $carry}]
      while {$d < $L} {
        set x [expr {$x0 + ($x1 - $x0) * $d / $L}]; set y [expr {$y0 + ($y1 - $y0) * $d / $L}]
        set n [stage $blk $m "${pfx}$k" $x $y $n]; incr k; set d [expr {$d + $STEP}]
      }
      set carry [expr {$L - ($d - $STEP)}]
    }
    return [list $n $k]
  }
  # register clock pins grouped by region
  foreach s {L R B T} { set G($s) {}; set XS($s) {} }
  foreach it [$clk getITerms] {
    set i [$it getInst]
    if {![regexp {DFF} [[$i getMaster] getName]]} continue
    set b [$i getBBox]; set x [expr {([$b xMin] + [$b xMax]) / 2}]; set y [expr {([$b yMin] + [$b yMax]) / 2}]
    if {$x < [$mb xMin]} { set s L } elseif {$x > [$mb xMax]} { set s R } elseif {$y < [$mb yMin]} { set s B } else { set s T }
    lappend G($s) $it; lappend XS($s) $x
  }
  foreach s {B T} {
    if {[llength $XS($s)] > 0} { set xs [lsort -integer $XS($s)]; set XM($s) [lindex $xs [expr {[llength $xs] / 2}]] } else { set XM($s) $xC }
  }
  set cb [[lindex [[$blk findBTerm clk] getBPins] 0] getBBox]; set px [expr {([$cb xMin] + [$cb xMax]) / 2}]
  set src [stage $blk $mB ctrunk_p [expr {($px + $xC) / 2}] [expr {$yB + 2 * $dy}] $clk]
  for {set k 0} {$k < $TDLY} {incr k} {
    set src [stage $blk $mD "ctrunk_d$k" [expr {$xC - int(6.0 * $u) + ($k % 20) * int(0.6 * $u)}] [expr {$yB + (4 + 2 * ($k / 20)) * $dy}] $src]
  }
  set n0 [stage $blk $mB ctrunk_0 $xC $yB $src]
  # polyline of each branch
  set P(B) [list [list $xC $yB] [list $XM(B) $yB]]
  set P(L) [list [list $xC $yB] [list $xL $yB]]
  set P(R) [list [list $xC $yB] [list $xR $yB]]
  set P(T) [list [list $xC $yB] [list $xL $yB] [list $xL $yT] [list $XM(T) $yT]]
  set msg {}
  foreach s {B L R T} {
    if {[llength $G($s)] == 0} { lappend msg "$s 0 registers (not built)"; continue }
    lassign [walk $blk $mB "ctrunk_[string tolower $s]" $P($s) $n0 $STEP] n ns
    lassign [lindex $P($s) end] ex ey
    for {set k 0} {$k < $PAD($s)} {incr k} { set n [stage $blk $mD "ctrunk_[string tolower $s]p$k" [expr {$ex + ($k % 10) * int(0.6 * $u)}] [expr {$ey + (2 + 2 * ($k / 10)) * $dy}] $n] }
    set b [mk $blk $mB "ctrunk_$s" $ex $ey]; [pin $b A] connect $n
    set ln [odb::dbNet_create $blk "clk_$s"]; $ln setSigType CLOCK; [pin $b Y] connect $ln
    foreach it $G($s) { $it disconnect; $it connect $ln }
    lappend msg "$s [llength $G($s)] (trunk $ns stages BUFx24 + $PAD($s) extra stages BUFx4, leaf root ([format %.0f [expr {$ex / $u}]], [format %.0f [expr {$ey / $u}]]) um)"
  }
  puts "CLKTRUNK10 delay chain $TDLY stages, root ([format %.0f [expr {$xC / $u}]], [format %.0f [expr {$yB / $u}]]) um, [expr {$STEP / $u}] um per stage; [join $msg {; }]"
}
clktrunk_run
