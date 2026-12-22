# tile v9 (plan A): long connections that cross / go around the hard block get repeaters planned along the channels before buffering (PRE_RESIZE_TCL).
#   Reason (v8 + place9 / diag10 / proto11): when buffering, OpenROAD places repeaters along the straight line over the hard block (v8: 55% of buffers), detailed placement squeezes them back into the channels,
#   leaving hundreds of um of unrepeated wire in between -> 2619 transition violations. Industry practice: plan repeaters for wires crossing large macros in advance (bus / feedthrough planning).
#   Rule: a logical connection (driver -> load) whose two ends are in different channels (left / right / top / bottom; hard-block pins first pushed to the center line of their side's channel), length > PLNMIN um
#     -> routed "start channel -> (via the top / bottom or left / right channel when on opposite sides) -> end channel", one PLNBUF every PLNS um, 40 lanes staggered.
#   Wires between repeaters are dont_touch (the repeaters themselves are not: otherwise repair_design reports RSZ-3006 when fixing "driver -> first repeater").
#   proto11 (tilev8, sweep): BUFx12f / 200 um -> 0 transition / capacitance violations, repeaters moved < 2 um, worst crossing setup +505 ps (ideal clock).
#   ORFS sources the hook inside a proc, so everything is in plan_run and the variables used are declared global.
proc pln_region {x y} {
  global mx0 my0 mx1 my1
  if {$x < $mx0} { return L }; if {$x > $mx1} { return R }; if {$y > $my1} { return T }; if {$y < $my0} { return B }; return M
}
proc pln_ept {it} {
  global mx0 my0 mx1 my1 xL xR yB yT
  if {[catch {set r [$it getBBox]}] || [$r xMax] <= [$r xMin]} { set r [[$it getInst] getBBox] }
  set x [expr {([$r xMin] + [$r xMax]) / 2}]; set y [expr {([$r yMin] + [$r yMax]) / 2}]
  if {[[$it getInst] getName] eq "u"} {
    set d [list [expr {$x - $mx0}] L [expr {$mx1 - $x}] R [expr {$y - $my0}] B [expr {$my1 - $y}] T]
    set best 1e18; set s M
    foreach {dd ss} $d { if {$dd < $best} { set best $dd; set s $ss } }
    switch $s { L { set x $xL } R { set x $xR } B { set y $yB } T { set y $yT } }
    return [list $x $y $s]
  }
  return [list $x $y [pln_region $x $y]]
}
proc pln_pin {i name} { foreach it [$i getITerms] { if {[[$it getMTerm] getName] eq $name} { return $it } }; return "" }
proc pln_walk {pts d} {
  set px [lindex $pts 0]; set py [lindex $pts 1]
  foreach {x y} [lrange $pts 2 end] {
    set l [expr {abs($x - $px) + abs($y - $py)}]
    if {$d <= $l} {
      if {$l == 0} { return [list $px $py] }
      return [list [expr {$px + ($x - $px) * $d / $l}] [expr {$py + ($y - $py) * $d / $l}]]
    }
    set d [expr {$d - $l}]; set px $x; set py $y
  }
  return [list $px $py]
}
proc plan_run {S_um MINLEN_um BUFM} {
  global mx0 my0 mx1 my1 xL xR yB yT u blk
  set db [ord::get_db]; set blk [ord::get_db_block]; set u [expr {double([[$db getTech] getDbUnitsPerMicron])}]
  set mB [$db findMaster $BUFM]; if {$mB eq "NULL"} { puts "PLAN_FAIL no $BUFM"; return }
  if {[$blk findInst pln0_0] ne "NULL"} { puts "PLAN already planned (pln0_0 exists), skipping"; return }
  set mb [[$blk findInst u] getBBox]
  set mx0 [$mb xMin]; set my0 [$mb yMin]; set mx1 [$mb xMax]; set my1 [$mb yMax]
  set die [$blk getDieArea]; set W [$die xMax]; set H [$die yMax]
  set xL [expr {$mx0 / 2}]; set xR [expr {($mx1 + $W) / 2}]; set yB [expr {$my0 / 2}]; set yT [expr {($my1 + $H) / 2}]
  # v9e: lanes in the top / bottom channels (y direction) spread over the channel height (v9d fixed them at center line +-12 um; only after the channels were widened could the top-level horizontal tracks be used);
  #   lanes in the left / right channels (x direction) stay at +-12 um (left/right channel width unchanged).
  set hyT [expr {($H - $my1) / 2.0}]; set hyB [expr {$my0 / 2.0}]
  set hy [expr {($hyT < $hyB ? $hyT : $hyB) - 3.0 * $u}]; if {$hy < 12.0 * $u} { set hy [expr {12.0 * $u}] }
  puts "PLAN lanes in top / bottom channels spread +-[format %.1f [expr {$hy / $u}]] um (left / right channels +-12 um)"
  # v9b: legalize first, then plan. v9 planned on the global placement (not legalized yet); 2438 cells had centers inside the hard-block area and were judged "inside the hard block" and skipped
  #   (v9 planned only 1767 connections; the prototype on the legalized placement had 4596). ORFS's later detailed placement legalizes again.
  set c0 0; foreach i [$blk getInsts] { if {[$i getName] eq "u"} continue; set b [$i getBBox]; set x [expr {([$b xMin] + [$b xMax]) / 2}]; set y [expr {([$b yMin] + [$b yMax]) / 2}]; if {$x > $mx0 && $x < $mx1 && $y > $my0 && $y < $my1} { incr c0 } }
  if {[catch {detailed_placement} e]} { puts "PLAN_WARN detailed_placement: $e" }
  set c1 0; foreach i [$blk getInsts] { if {[$i getName] eq "u"} continue; set b [$i getBBox]; set x [expr {([$b xMin] + [$b xMax]) / 2}]; set y [expr {([$b yMin] + [$b yMax]) / 2}]; if {$x > $mx0 && $x < $mx1 && $y > $my0 && $y < $my1} { incr c1 } }
  puts "PLAN legalized before planning: cells with centers inside the hard-block area $c0 -> $c1"
  set S [expr {int($S_um * $u)}]; set MINLEN [expr {int($MINLEN_um * $u)}]
  puts "PLAN spacing $S_um um, minimum $MINLEN_um um, buffer $BUFM; channel center lines x [expr {$xL/$u}] / [expr {$xR/$u}], y [expr {$yB/$u}] / [expr {$yT/$u}]"
  # 1) find the connections to plan
  set todo {}; set seen 0
  foreach net [$blk getNets] {
    set st [$net getSigType]; if {$st eq "POWER" || $st eq "GROUND" || $st eq "CLOCK"} continue
    set drv ""
    foreach it [$net getITerms] { if {[$it isOutputSignal]} { set drv $it } }
    if {$drv eq ""} continue
    if {[regexp {^TIE} [[[$drv getInst] getMaster] getName]]} continue
    lassign [pln_ept $drv] xs ys ss
    foreach it [$net getITerms] {
      if {![$it isInputSignal]} continue
      incr seen
      lassign [pln_ept $it] xt yt tt
      # v2: long connections between opposite sides (left <-> right, top <-> bottom) and adjacent sides (e.g. left -> bottom) are all planned. The first prototype planned only opposite sides,
      #   leaving 350 violations on the wire buffers repair_design added itself: on adjacent-side wires it inserts along the straight line (over the hard block), and detailed placement moves them away.
      if {$ss eq $tt || [lsearch {L R T B} $ss] < 0 || [lsearch {L R T B} $tt] < 0} continue
      if {abs($xs - $xt) + abs($ys - $yt) < $MINLEN} continue
      lappend todo [list $it $xs $ys $ss $xt $yt $tt]
    }
  }
  puts "PLAN connections $seen, to plan [llength $todo]"
  
  # 2) polyline + repeater positions for each connection
  set DT {}; set cid 0; set nbuf 0; array set PL {}; array set CLS {}; set lenlist {}
  foreach t $todo {
    lassign $t sit xs ys ss xt yt tt
    set lane [expr {$cid % 40}]; set off [expr {int(($lane - 20) * 0.6 * $u)}]; set offy [expr {int(($lane - 20) * $hy / 20.0)}]
    set phase [expr {(($cid / 40) % 10) * $S / 10}]
    set cxs [expr {($ss eq "L" ? $xL : $xR) + $off}]; set cys [expr {($ss eq "T" ? $yT : $yB) + $offy}]
    set cxt [expr {($tt eq "L" ? $xL : $xR) + $off}]; set cyt [expr {($tt eq "T" ? $yT : $yB) + $offy}]
    if {($ss eq "L" || $ss eq "R") && ($tt eq "T" || $tt eq "B")} {
      set pts [list $xs $ys $cxs $ys $cxs $cyt $xt $cyt $xt $yt]
    } elseif {($ss eq "T" || $ss eq "B") && ($tt eq "L" || $tt eq "R")} {
      set pts [list $xs $ys $xs $cys $cxt $cys $cxt $yt $xt $yt]
    } elseif {$ss eq "L" || $ss eq "R"} {
      set yb [expr {(abs($ys - $yT) + abs($yt - $yT) <= abs($ys - $yB) + abs($yt - $yB)) ? $yT : $yB}]
      set yb [expr {$yb + $offy}]
      set xa [expr {($ss eq "L" ? $xL : $xR) + $off}]; set xb [expr {($tt eq "L" ? $xL : $xR) + $off}]
      set pts [list $xs $ys $xa $ys $xa $yb $xb $yb $xb $yt $xt $yt]
    } else {
      set xc [expr {(abs($xs - $xL) + abs($xt - $xL) <= abs($xs - $xR) + abs($xt - $xR)) ? $xL : $xR}]
      set xc [expr {$xc + $off}]
      set ya [expr {($ss eq "T" ? $yT : $yB) + $offy}]; set yb2 [expr {($tt eq "T" ? $yT : $yB) + $offy}]
      set pts [list $xs $ys $xs $ya $xc $ya $xc $yb2 $xt $yb2 $xt $yt]
    }
    set L 0; set px [lindex $pts 0]; set py [lindex $pts 1]
    foreach {x y} [lrange $pts 2 end] { set L [expr {$L + abs($x - $px) + abs($y - $py)}]; set px $x; set py $y }
    lappend lenlist [expr {$L / $u}]
    set pos {}
    for {set k 1} {1} {incr k} {
      set d [expr {$k * $S - $phase}]
      if {$d < $S / 4} continue
      if {$d > $L - $S / 3} break
      lappend pos [pln_walk $pts $d]
    }
    # reconnect: original net -> repeater 1 -> ... -> repeater k -> end point
    set net [$sit getNet]; $sit disconnect; set src $net; set k 0
    foreach p $pos {
      lassign $p x y
      set b [odb::dbInst_create $blk $mB "pln${cid}_$k"]
      $b setLocation [expr {int($x)}] [expr {int($y)}]; $b setPlacementStatus PLACED
      [pln_pin $b A] connect $src
      set n [odb::dbNet_create $blk "plnn${cid}_$k"]; [pln_pin $b Y] connect $n; set src $n
      lappend DT $b $n
      set PL([$b getName]) [list [expr {int($x)}] [expr {int($y)}]]
      incr k; incr nbuf
    }
    $sit connect $src
    set c "$ss->$tt"; if {[info exists CLS($c)]} { incr CLS($c) } else { set CLS($c) 1 }
    incr cid
  }
  # set dont_touch only after everything is connected (if set first, the next repeater cannot be connected: ODB-0373).
  #   Only the wires between repeaters, not the repeaters: in the first try the repeaters were set too, and when repair_design wanted to insert buffers on the "driver -> first repeater" wire
  #   it could not touch the repeater input pin, reported RSZ-3006 and stopped (only a small part was repaired).
  set dterr 0; foreach {b n} $DT { if {[catch {$n setDoNotTouch 1}]} { incr dterr } }
  puts "PLAN dont_touch set on [expr {[llength $DT] / 2}] wires (failed $dterr)"
  set ll [lsort -real $lenlist]
  puts "PLAN repeater area [format %.0f [expr {$nbuf * [$mB getWidth] * [$mB getHeight] / $u / $u}]] um^2"
  puts "PLAN planned $cid connections, repeaters $nbuf; path length median [format %.0f [lindex $ll [expr {[llength $ll] / 2}]]] um, max [format %.0f [lindex $ll end]] um"
  foreach c [lsort [array names CLS]] { puts "PLAN class $c: $CLS($c)" }
  set dt 0; catch { foreach n [$blk getNets] { if {[regexp {^plnn} [$n getName]] && [$n isDoNotTouch]} { incr dt } } }
  puts "PLAN dont_touch repeater wires $dt"
  
}
