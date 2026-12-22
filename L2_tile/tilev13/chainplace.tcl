source /gds/sigrc.tcl
# tile h3: before global placement (PRE_GLOBAL_PLACE_TCL) the chain registers are fixed in the left and right channels.
#   h2 diagnosis: placement scattered u_dq / u_dm / uq / u_um all around the hard block (hundreds in the top and bottom channels too) -> the clock tree wraps all the way around (skew 1.7 ns), and the chains detour.
#   Industry practice: pipeline / repeater registers around a macro are fixed on the side of their port by direction. One cycle crosses the hard block exactly once (on M8 / M9; no buffers can be placed over it).
#   downstream (dn_in on the left, dn_out on the right): u_dm[k] (1st flip-flop back from dn_out[k]) goes in the right channel, u_dq[k] (one more back) in the left channel;
#   upstream (up_in on the right, up_out on the left): u_um[k] (1st back from up_out[k]) goes in the left channel, uq[k] (one more back) in the right channel.
#   y = row of the port; if occupied, search the nearest free spot left/right in the same row (only within the channel's row segment). Status FIRM. Prints "CHAINPLACE dn OK n / up OK n".
# ORFS sources this file inside a proc: declare top-level variables as global first
global blk u die W XL XR SEG ys NR OCC halo nblk res
set blk [ord::get_db_block]
set u [expr double([[[ord::get_db] getTech] getDbUnitsPerMicron])]
set die [$blk getDieArea]; set W [expr [$die xMax] - [$die xMin]]
set XL [expr int([$die xMin] + 35.0 * $u)]; set XR [expr int([$die xMax] - 35.0 * $u)]   ;# channel center lines (channels 30 um wide; tile_step changes this with sed)
proc drv_it {net} {
  if {$net eq "" || $net eq "NULL"} { return "" }
  foreach it [$net getITerms] { if {[$it isOutputSignal]} { return $it } }
  return ""
}
proc in_net {inst} {
  foreach it [$inst getITerms] { if {[$it isInputSignal]} { return [$it getNet] } }
  return ""
}
proc back_ff {net} {
  for {set n 0} {$n < 8} {incr n} {
    set it [drv_it $net]
    if {$it eq ""} { return "" }
    set inst [$it getInst]; set m [[$inst getMaster] getName]
    if {[regexp {DFF} $m]} { return $inst }
    if {![regexp {^(INV|BUF|HB)} $m]} { return "" }
    set net [in_net $inst]
  }
  return ""
}
proc d_net {inst} {
  foreach it [$inst getITerms] { if {[[$it getMTerm] getName] eq "D"} { return [$it getNet] } }
  return ""
}
foreach v {SEG OCC} { if {[array exists $v]} { array unset $v } }
array set SEG {}; set ys {}
foreach r [$blk getRows] {
  set bb [$r getBBox]; set y0 [$bb yMin]
  if {![info exists SEG($y0)]} { set SEG($y0) {}; lappend ys $y0 }
  lappend SEG($y0) [list [$bb xMin] [$bb xMax] [[$r getSite] getWidth] [$r getOrient] [$bb yMax]]
}
set ys [lsort -integer -unique $ys]; set NR [llength $ys]
proc lvl_of {y} {
  global ys NR
  set lo 0; set hi [expr $NR - 1]
  while {$lo < $hi} { set mid [expr ($lo + $hi + 1) / 2]; if {[lindex $ys $mid] <= $y} { set lo $mid } else { set hi [expr $mid - 1] } }
  return $lo
}
array set OCC {}
set halo [expr int(1.0 * $u)]
proc occupy {x0 y0 x1 y1 h} {
  global OCC ys NR SEG
  for {set r [lvl_of $y0]} {$r < $NR} {incr r} {
    set ly [lindex $ys $r]
    if {$ly >= $y1} break
    if {[lindex $SEG($ly) 0 4] <= $y0} continue
    lappend OCC($r) [list [expr $x0 - $h] [expr $x1 + $h]]
  }
}
set nblk 0
foreach i [$blk getInsts] {
  if {[$i getPlacementStatus] in {FIRM LOCKED COVER}} {
    set bb [$i getBBox]; set h [expr {[[$i getMaster] isBlock] ? $halo : 0}]
    occupy [$bb xMin] [$bb yMin] [$bb xMax] [$bb yMax] $h; incr nblk
  }
}
# position nearest to x in row r that fits width w (entirely within one row segment, no overlap); only searches the segment (channel) containing x, never crossing into another segment
proc free_x {r x w} {
  global OCC ys SEG
  foreach sg $SEG([lindex $ys $r]) {
    lassign $sg sx0 sx1 sw o
    if {$x < $sx0 - 40 * $sw || $x > $sx1 + 40 * $sw} continue
    set c0 [expr $sx0 + (($x - $sx0) / $sw) * $sw]
    if {$c0 < $sx0} { set c0 $sx0 }
    if {$c0 + $w > $sx1} { set c0 [expr $sx0 + (($sx1 - $w - $sx0) / $sw) * $sw] }
    for {set k 0} {$k < 1000} {incr k} {
      foreach s [list $k [expr -$k]] {
        set c [expr $c0 + $s * $sw]
        if {$c < $sx0 || $c + $w > $sx1} continue
        set ok 1
        if {[info exists OCC($r)]} { foreach iv $OCC($r) { if {$c < [lindex $iv 1] && $c + $w > [lindex $iv 0]} { set ok 0; break } } }
        if {$ok} { return [list $c $o] }
      }
    }
  }
  return ""
}
# if it does not fit, try neighboring rows above and below (at most +-6 rows)
proc put {inst x y} {
  global ys NR
  set r0 [lvl_of $y]; set w [[$inst getMaster] getWidth]
  foreach d {0 1 -1 2 -2 3 -3 4 -4 5 -5 6 -6} {
    set r [expr $r0 + $d]; if {$r < 0 || $r >= $NR} continue
    set b [free_x $r $x $w]
    if {$b ne ""} {
      lassign $b c o; set ly [lindex $ys $r]
      $inst setPlacementStatus PLACED; $inst setOrient $o; $inst setLocation $c $ly; $inst setPlacementStatus FIRM
      occupy $c $ly [expr $c + $w] [expr $ly + 1] 0
      return 1
    }
  }
  return 0
}
# one chain: output port opat (dn_out / up_out); 1st flip-flop goes to x1, 2nd to x2
proc chain {tag opat x1 x2} {
  global blk
  set ok 0; set miss 0; set nc 0; set ex {}
  foreach t [$blk getBTerms] {
    if {![regexp "^${opat}\\\[(\\d+)\\\]\$" [$t getName] -> k]} continue
    set net [$t getNet]; set f1 [back_ff $net]
    if {$f1 eq ""} {
      set it [drv_it $net]
      if {$it ne "" && [regexp {^TIE} [[[$it getInst] getMaster] getName]]} { incr nc } else { incr miss; if {[llength $ex] < 3} { lappend ex "$opat\[$k\]: 1st flip-flop not found" } }
      continue
    }
    set f2 [back_ff [d_net $f1]]
    if {$f2 eq ""} { incr miss; if {[llength $ex] < 3} { lappend ex "$opat\[$k\]: 2nd flip-flop not found ([$f1 getName])" }; continue }
    set pb [[lindex [$t getBPins] 0] getBBox]; set y [expr ([$pb yMin] + [$pb yMax]) / 2]
    if {[put $f1 $x1 $y] && [put $f2 $x2 $y]} { incr ok } else { incr miss; if {[llength $ex] < 3} { lappend ex "$opat\[$k\]: does not fit" } }
  }
  puts "CHAINPLACE $tag OK $ok (constant bits $nc, failed $miss)"
  foreach e $ex { puts "CHAINPLACE_MISS $e" }
}
puts "CHAINPLACE fixed cells $nblk; left channel x = [expr $XL / $u] um, right channel x = [expr $XR / $u] um"
# tile v10: with CP10=1 use cp10.tcl instead (the middle stage goes to the midpoint of the two segments); the chain / sel / top below are no longer run
if {[info exists ::env(CP10)] && $::env(CP10) == 1} { source [file join [file dirname [info script]] cp10.tcl]; return }
chain dn dn_out $XR $XL
chain up up_out $XL $XR
# tile v9 (plan B): upstream select registers sel_ro / sel_ow fixed at the center of the right channel (they only feed the selector before uq, which is in the right channel).
#   v7 intended them next to uq, but the placer put them on the left (their inputs come from u_dql on the left); as a result one bit fanned out to ~265 gates across the hard block (diag10).
set nsel 0
foreach i [$blk getInsts] {
  set nm [string map {\\ {}} [$i getName]]
  if {![regexp {^sel_(ro|ow)} $nm] || ![regexp {DFF} [[$i getMaster] getName]]} continue
  if {[put $i $XR [expr {([$die yMin] + [$die yMax]) / 2}]]} { incr nsel }
}
puts "CHAINPLACE sel $nsel (should be 2)"
# tile v9b: registers driving the hard block's top-edge input pins (mainly u_dl -> ms_rd / rs_* / r_*) are fixed to the top corners of the left / right channels (by whether the pin is in the left or right half).
#   Then the top channel has no registers and the clock needs no branch into it (v9: that branch had to cross the hard block and was ~0.9 ns later than the others);
#   the register -> top-edge pin wire takes a "left (right) -> top" corner route, handled by the repeater planning before buffering (plan.tcl).
proc put_near {inst x y} {
  global u
  for {set k 0} {$k < 40} {incr k} { if {[put $inst $x [expr {$y - int($k * 3.0 * $u)}]]} { return 1 } }
  return 0
}
set ui [$blk findInst u]; set mb [$ui getBBox]; set xmid [expr {([$mb xMin] + [$mb xMax]) / 2}]
set ntop 0; set ntf 0; set ntk 0
foreach it [$ui getITerms] {
  if {![$it isInputSignal] || [$it getNet] eq "NULL"} continue
  if {[catch {set r [$it getBBox]}]} continue
  set py [expr {([$r yMin] + [$r yMax]) / 2}]; set px [expr {([$r xMin] + [$r xMax]) / 2}]
  if {[$mb yMax] - $py > [$mb xMax] - $px || [$mb yMax] - $py > $px - [$mb xMin] || [$mb yMax] - $py > int(2.0 * $u)} continue
  set f [back_ff [$it getNet]]; if {$f eq ""} continue
  if {[$f getPlacementStatus] in {FIRM LOCKED}} { incr ntk; continue }
  set x [expr {$px < $xmid ? $XL : $XR}]
  if {[put_near $f $x [expr {[$die yMax] - int(20.0 * $u)}]]} { incr ntop } else { incr ntf }
}
puts "CHAINPLACE top registers of top-edge pins fixed to the top corners: $ntop (did not fit $ntf, already fixed $ntk)"

