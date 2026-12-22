# tile v10: chain registers "placed at the midpoint of their two segments" (chainplace.tcl sources this file when CP10=1, replacing the chain / sel / top sections).
#   d24 (tilev9d after routing): all violations are geometric -- the distance to cover in one cycle > what lower metal can cover in one cycle (~1100 ~ 1200 um, measured ~0.93 ps/um):
#     uq -> u_um -221 (uq in the right channel, u_um in the left, half way around the hard block ~1600 um); hard-block top-left output -> uq (right channel) -180;
#     u_dl -> hard-block input -168 / u_dql (spread over the whole tile) <- dn_in -129; u_dq -> u_dm (left -> right) -116.
#   In the RTL each chain already has two stages (u_dq -> u_dm, uq -> u_um, u_dql -> u_dl); the intent of v5 was "one cycle covers only half a tile";
#     v9's chainplace put the second stage in the opposite channel. Here: the first / last stage sits against the port, and the middle stage goes to the "midpoint" of the segments before and after it.
#   The channels form a ring (center lines: x = hard-block left edge / 2 and (hard-block right edge + width) / 2, same for y, as in plan.tcl); distance between two points = the shorter way around this ring.
#   For each bit: take a candidate point every S microns on the ring, choose the point minimizing the max of "distance to all related points (previous / next stage / hard-block pins / ports) + bias".
#     Bias: hard-block input pins +300 um (hard-block input setup is tighter than a register's; d24: u_dl -> aw_data has only ~860 ps), others 0.
#   Only FIRM flip-flops count as related (placed by us); at PRE_GLOBAL_PLACE other cells are PLACED by 3_1 (pin-agnostic global placement), so their positions cannot be trusted.
#   Order: 1) u_dq / u_dql against dn_in, u_um against up_out (same y)  2) u_dm, uq, u_dl at midpoints  3) sel_ro / sel_ow at the midpoint of the uq they drive and their source
#   Prints "CP10 <class> placed n | failed | longest segment max / median um | bits > 1000 um". The distances are estimates along the channel center lines, excluding the few microns into the pins.
global blk u die XL XR YB YT RW RH RP mx0 my0 mx1 my1 CPSTEP MBIAS ys NR KMAX KN5 KN7 E2
set ui [$blk findInst u]; set mbb [$ui getBBox]
set mx0 [$mbb xMin]; set my0 [$mbb yMin]; set mx1 [$mbb xMax]; set my1 [$mbb yMax]
set XL [expr {$mx0 / 2}]; set XR [expr {($mx1 + [$die xMax]) / 2}]; set YB [expr {$my0 / 2}]; set YT [expr {($my1 + [$die yMax]) / 2}]
set RW [expr {$XR - $XL}]; set RH [expr {$YT - $YB}]; set RP [expr {2 * ($RW + $RH)}]
set CPSTEP [expr {int((([info exists ::env(CP10STEP)]) ? $::env(CP10STEP) : 5) * $u)}]
set MBIAS [expr {int((([info exists ::env(CP10MB)]) ? $::env(CP10MB) : 300) * $u)}]
puts "CP10 ring: x [expr {$XL / $u}] / [expr {$XR / $u}], y [expr {$YB / $u}] / [expr {$YT / $u}] um, perimeter [expr {$RP / $u}] um; candidate spacing [expr {$CPSTEP / $u}] um, hard-block input bias [expr {$MBIAS / $u}] um"

# ---- ring coordinate: s = 0 at the bottom-left corner, counterclockwise: bottom -> right -> top -> left
proc ring_s {x y} {
  global XL XR YB YT RW RH
  if {$x < $XL} { set x $XL }; if {$x > $XR} { set x $XR }; if {$y < $YB} { set y $YB }; if {$y > $YT} { set y $YT }
  set dB [expr {$y - $YB}]; set dT [expr {$YT - $y}]; set dL [expr {$x - $XL}]; set dR [expr {$XR - $x}]
  set m [lindex [lsort -integer [list $dB $dT $dL $dR]] 0]
  if {$m == $dB} { return [expr {$x - $XL}] }
  if {$m == $dR} { return [expr {$RW + $y - $YB}] }
  if {$m == $dT} { return [expr {$RW + $RH + $XR - $x}] }
  return [expr {2 * $RW + $RH + $YT - $y}]
}
proc ring_xy {s} {
  global XL XR YB YT RW RH RP
  set s [expr {$s % $RP}]
  if {$s <= $RW} { return [list [expr {$XL + $s}] $YB] }
  if {$s <= $RW + $RH} { return [list $XR [expr {$YB + $s - $RW}]] }
  if {$s <= 2 * $RW + $RH} { return [list [expr {$XR - ($s - $RW - $RH)}] $YT] }
  return [list $XL [expr {$YT - ($s - 2 * $RW - $RH)}]]
}
proc rd {a b} { global RP; set d [expr {abs($a - $b)}]; return [expr {$d < $RP - $d ? $d : $RP - $d}] }
# anchors: {{s bias} ...} -> {s_best maxdist}
proc best_s {anchors} {
  global RP CPSTEP
  set bs 0; set bm -1
  for {set s 0} {$s < $RP} {incr s $CPSTEP} {
    set m 0
    foreach a $anchors { set d [expr {[rd $s [lindex $a 0]] + [lindex $a 1]}]; if {$d > $m} { set m $d } }
    if {$bm < 0 || $m < $bm} { set bm $m; set bs $s }
  }
  return [list $bs $bm]
}
# ---- connectivity (through at most depth levels of combinational logic)
proc pinpos {it} { set b [$it getBBox]; return [list [expr {([$b xMin] + [$b xMax]) / 2}] [expr {([$b yMin] + [$b yMax]) / 2}]] }
proc btpos {bt} { set b [[lindex [$bt getBPins] 0] getBBox]; return [list [expr {([$b xMin] + [$b xMax]) / 2}] [expr {([$b yMin] + [$b yMax]) / 2}]] }
proc instpos {i} { set b [$i getBBox]; return [list [expr {([$b xMin] + [$b xMax]) / 2}] [expr {([$b yMin] + [$b yMax]) / 2}]] }
proc isff {i} { return [regexp {DFF} [[$i getMaster] getName]] }
# sources: {kind obj} kind = P (input port) / M (hard-block output pin iterm) / F (flip-flop inst)
proc cp_srcs {net depth} {
  if {$net eq "" || $net eq "NULL"} { return {} }
  set st [$net getSigType]; if {$st eq "POWER" || $st eq "GROUND" || $st eq "CLOCK"} { return {} }
  foreach bt [$net getBTerms] { if {[$bt getIoType] eq "INPUT"} { return [list [list P $bt]] } }
  foreach it [$net getITerms] {
    if {![$it isOutputSignal]} continue
    set i [$it getInst]
    if {[[$i getMaster] isBlock]} { return [list [list M $it]] }
    if {[isff $i]} { return [list [list F $i]] }
    if {$depth <= 0} { return {} }
    set out {}
    foreach j [$i getITerms] { if {[$j isInputSignal]} { lappend out {*}[cp_srcs [$j getNet] [expr {$depth - 1}]] } }
    return $out
  }
  return {}
}
# sinks: {kind obj} kind = P (output port) / M (hard-block input pin iterm) / F (flip-flop inst)
proc cp_sinks {net depth} {
  if {$net eq "" || $net eq "NULL"} { return {} }
  set out {}
  foreach bt [$net getBTerms] { if {[$bt getIoType] eq "OUTPUT"} { lappend out [list P $bt] } }
  foreach it [$net getITerms] {
    if {![$it isInputSignal]} continue
    set i [$it getInst]
    if {[[$i getMaster] isBlock]} { lappend out [list M $it]; continue }
    if {[isff $i]} { lappend out [list F $i]; continue }
    if {$depth <= 0} continue
    foreach j [$i getITerms] { if {[$j isOutputSignal]} { lappend out {*}[cp_sinks [$j getNet] [expr {$depth - 1}]] } }
  }
  return $out
}
proc qnet {i} { foreach it [$i getITerms] { if {[$it isOutputSignal]} { return [$it getNet] } }; return "" }
# one connection point -> {s bias}; returns "" for a flip-flop not yet placed
proc cp_anchor {e} {
  global MBIAS
  lassign $e k o
  switch $k {
    P { lassign [btpos $o] x y; return [list [ring_s $x $y] 0] }
    M { lassign [pinpos $o] x y; return [list [ring_s $x $y] [expr {[$o isInputSignal] ? $MBIAS : 0}]] }
    F { if {[$o getPlacementStatus] ni {FIRM LOCKED}} { return "" }; lassign [instpos $o] x y; return [list [ring_s $x $y] 0] }
  }
  return ""
}
# when placing: search left/right in the midpoint's row first, then expand up/down (at most +-80 rows ~ 22 um)
proc put2 {inst x y} {
  global ys NR
  set r0 [lvl_of $y]; set w [[$inst getMaster] getWidth]
  for {set d 0} {$d <= 80} {incr d} {
    if {$d == 0} { set rr [list $r0] } else { set rr [list [expr {$r0 + $d}] [expr {$r0 - $d}]] }
    foreach r $rr {
      if {$r < 0 || $r >= $NR} continue
      set b [free_x $r $x $w]
      if {$b ne ""} {
        lassign $b c o; set ly [lindex $ys $r]
        $inst setPlacementStatus PLACED; $inst setOrient $o; $inst setLocation $c $ly; $inst setPlacementStatus FIRM
        occupy $c $ly [expr {$c + $w}] [expr {$ly + 1}] 0
        return 1
      }
    }
  }
  return 0
}
# statistics + print
proc cp_rep {tag ok fail ms} {
  global u
  set n [llength $ms]
  if {$n == 0} { puts "CP10 $tag placed $ok | failed $fail | (no distances)"; return }
  set s [lsort -integer $ms]; set big 0; foreach m $ms { if {$m > 1000.0 * $u} { incr big } }
  puts "CP10 $tag placed $ok | failed $fail | longest segment max [format %.0f [expr {[lindex $s end] / $u}]] / median [format %.0f [expr {[lindex $s [expr {$n / 2}]] / $u}]] um | $big bits > 1000 um"
}
# place at the midpoint: inst + its related points (sources + sinks)
# itemized statistics (s25b): longest distance per class per kind of related point (excluding bias), bits with hard-block input distance > 500 / 700 um, bits driving >= 2 hard-block edges
array set KMAX {}; array set KN5 {}; array set KN7 {}; array set E2 {}
proc cp_kind {e} {
  lassign $e k o
  if {$k eq "M"} { return [expr {[$o isInputSignal] ? "hb_input" : "hb_output"}] }
  return [expr {$k eq "P" ? "port" : "flop"}]
}
proc cp_edge {it} {
  global mx0 my0 mx1 my1
  lassign [pinpos $it] x y
  set d [list [expr {$x - $mx0}] L [expr {$mx1 - $x}] R [expr {$y - $my0}] B [expr {$my1 - $y}] T]
  set best ""; set bd -1
  foreach {v n} $d { if {$bd < 0 || $v < $bd} { set bd $v; set best $n } }
  return $best
}
proc cp_center {inst ends tag} {
  global KMAX KN5 KN7 E2 u
  set A {}; set K {}; set miss 0; set edges {}
  foreach e $ends {
    set a [cp_anchor $e]
    if {$a eq ""} { incr miss; continue }
    lappend A $a; lappend K [cp_kind $e]
    if {[lindex $e 0] eq "M" && [[lindex $e 1] isInputSignal]} { lappend edges [cp_edge [lindex $e 1]] }
  }
  if {[llength $A] == 0} { return [list 0 -1 $miss] }
  lassign [best_s $A] s m; lassign [ring_xy $s] x y
  set mi 0
  foreach a $A k $K {
    set d [rd $s [lindex $a 0]]
    if {![info exists KMAX($tag,$k)] || $d > $KMAX($tag,$k)} { set KMAX($tag,$k) $d }
    if {$k eq "hb_input" && $d > $mi} { set mi $d }
  }
  if {$mi > 500.0 * $u} { if {[info exists KN5($tag)]} { incr KN5($tag) } else { set KN5($tag) 1 } }
  if {$mi > 700.0 * $u} { if {[info exists KN7($tag)]} { incr KN7($tag) } else { set KN7($tag) 1 } }
  if {[llength [lsort -unique $edges]] >= 2} { if {[info exists E2($tag)]} { incr E2($tag) } else { set E2($tag) 1 } }
  if {[put2 $inst $x $y]} { return [list 1 $m $miss] }
  return [list 0 $m $miss]
}
proc cp_kinds {tag} {
  global KMAX KN5 KN7 E2 u
  set o {}
  foreach k {port flop hb_input hb_output} { if {[info exists KMAX($tag,$k)]} { lappend o "$k [format %.0f [expr {$KMAX($tag,$k) / $u}]]" } }
  set n5 [expr {[info exists KN5($tag)] ? $KN5($tag) : 0}]; set n7 [expr {[info exists KN7($tag)] ? $KN7($tag) : 0}]; set e2 [expr {[info exists E2($tag)] ? $E2($tag) : 0}]
  puts "CP10   $tag itemized longest (excluding bias, um): [join $o { | }]; $n5 bits > 500 um to hard-block inputs, $n7 bits > 700 um; $e2 bits driving >= 2 hard-block edges"
}

# ---------- 1) the port stage: u_dq / u_um (counted back from the output port) and u_dql (by the source port of D)
set DM {}; set UQ {}; set okq 0; set oku 0; set f1 0; set nconst 0
foreach t [$blk getBTerms] {
  set nm [$t getName]
  if {[regexp {^dn_out\[(\d+)\]$} $nm]} { set dir dn } elseif {[regexp {^up_out\[(\d+)\]$} $nm]} { set dir up } else continue
  set a [back_ff [$t getNet]]
  if {$a eq ""} {
    set it [drv_it [$t getNet]]
    if {$it ne "" && [regexp {^TIE} [[[$it getInst] getMaster] getName]]} { incr nconst } else { incr f1 }
    continue
  }
  set b [back_ff [d_net $a]]; if {$b eq ""} { incr f1; continue }
  set pb [[lindex [$t getBPins] 0] getBBox]; set y [expr {([$pb yMin] + [$pb yMax]) / 2}]
  if {$dir eq "dn"} {
    # dn: a = u_dm (midpoint), b = u_dq (against dn_in, same y as dn_out; pins aligned in pairs)
    if {[put2 $b $XL $y]} { incr okq } else { incr f1 }
    lappend DM [list $a $t]
  } else {
    # up: a = u_um (against up_out), b = uq (midpoint)
    if {[put2 $a $XL $y]} { incr oku } else { incr f1 }
    lappend UQ $b
  }
}
puts "CP10 against ports: u_dq $okq, u_um $oku (constant bits $nconst, failed $f1)"
set okl 0; set fl 0; set DL {}
foreach i [$blk getInsts] {
  set nm [string map {\\ {}} [$i getName]]
  if {![isff $i]} continue
  if {[regexp {^u_dql/} $nm]} {
    set P {}; foreach e [cp_srcs [d_net $i] 4] { if {[lindex $e 0] eq "P"} { lappend P [lindex $e 1] } }
    if {[llength $P] == 0} { incr fl; continue }
    lassign [btpos [lindex $P 0]] x y
    if {[put2 $i $XL $y]} { incr okl } else { incr fl }
  } elseif {[regexp {^u_dl/} $nm]} { lappend DL $i }
}
puts "CP10 against ports: u_dql $okl (failed / port not found $fl)"

# ---------- 2) midpoints: u_dm (u_dq -> dn_out), uq (up_in / hard-block outputs -> uq -> u_um), u_dl (u_dql -> hard-block inputs)
set ok 0; set fail 0; set ms {}; set miss 0
foreach x $DM {
  lassign $x a t
  set E [list [list P $t]]; foreach e [cp_srcs [d_net $a] 4] { lappend E $e }
  lassign [cp_center $a $E dm] o m mi; incr miss $mi
  if {$o} { incr ok; lappend ms $m } else { incr fail }
}
set okdm $ok; cp_rep "u_dm (u_dq -> midpoint -> dn_out)" $ok $fail $ms; if {$miss} { puts "CP10   unplaced flip-flops among u_dm related points: $miss" }; cp_kinds dm
set ok 0; set fail 0; set ms {}; set miss 0; set nm_src {}
foreach i $UQ {
  set E [cp_srcs [d_net $i] 6]; foreach e [cp_sinks [qnet $i] 4] { lappend E $e }
  # select registers sel_ro / sel_ow are not placed yet and do not count (anchor returns "")
  lassign [cp_center $i $E uq] o m mi; incr miss $mi
  if {$o} { incr ok; lappend ms $m } else { incr fail }
}
set okuq $ok; cp_rep "uq (up_in / hard-block outputs -> midpoint -> u_um)" $ok $fail $ms; if {$miss} { puts "CP10   unplaced flip-flops among uq related points: $miss (should be mainly sel_ro / sel_ow)" }; cp_kinds uq
# ---------- 2b) u_dl cloned per hard-block edge (s25b: 376 bits drive >= 2 hard-block edges at once, e.g. low data bits go both to r_wdata / m_wdata on the left
#   and to d_wdata / s_wdata on the bottom, ~1400 um apart, so wherever one register goes it is at least ~700 um from the farthest pin; raising the bias does not help, 162 bits stay > 700 um).
#   Method (industry register cloning): clone the flip-flop together with the single-fanout INV / BUF after it, D / clock connected to the original nets, group the hard-block pins by edge,
#   keep the edge with the most pins for the original and make one copy per other edge. Function identical (same D, same clock, same cycle); RTL / tbv7 need no change.
#   CP10CLONE=0 disables it. Prints "CP10 u_dl clone: ...".
proc cp_tail {ff} {
  set stages {}; set net [qnet $ff]
  for {set k 0} {$k < 6} {incr k} {
    if {$net eq "" || $net eq "NULL"} break
    set ld {}; foreach it [$net getITerms] { if {[$it isInputSignal]} { lappend ld $it } }
    if {[llength $ld] != 1 || [llength [$net getBTerms]] > 0} break
    set i [[lindex $ld 0] getInst]
    if {[[$i getMaster] isBlock] || ![regexp {^(INV|BUF|HB|CKINV)} [[$i getMaster] getName]]} break
    lappend stages $i; set net [qnet $i]
  }
  return [list $stages $net]
}
proc cp_clone {ff stages k} {
  global blk
  set nf [odb::dbInst_create $blk [$ff getMaster] "u_dlc_$k"]
  set prev ""
  foreach it [$ff getITerms] {
    set mt [$it getMTerm]; set nm [$mt getName]; set ci [$nf findITerm $nm]
    if {[$it isInputSignal] || [$mt getSigType] eq "CLOCK"} { set n [$it getNet]; if {$n ne "NULL" && $n ne ""} { $ci connect $n } }
    if {[$it isOutputSignal]} { set prev [odb::dbNet_create $blk "u_dlcn_${k}_0"]; $ci connect $prev }
  }
  set j 0
  foreach st $stages {
    incr j
    set ns [odb::dbInst_create $blk [$st getMaster] "u_dlc_${k}_s$j"]
    foreach it [$ns getITerms] {
      if {[$it isInputSignal]} { $it connect $prev } elseif {[$it isOutputSignal]} { set prev [odb::dbNet_create $blk "u_dlcn_${k}_$j"]; $it connect $prev }
    }
  }
  return [list $nf $prev]
}
set ncl 0; set nbits 0; set nmv 0
if {![info exists ::env(CP10CLONE)] || $::env(CP10CLONE) != 0} {
  set DL2 {}
  foreach i $DL {
    lassign [cp_tail $i] stages fnet
    if {$fnet eq "" || $fnet eq "NULL"} continue
    array unset G; array set G {}
    foreach it [$fnet getITerms] {
      if {![$it isInputSignal] || ![[[$it getInst] getMaster] isBlock]} continue
      lappend G([cp_edge $it]) $it
    }
    if {[array size G] < 2} continue
    set keep ""; set kn -1
    foreach e [array names G] { if {[llength $G($e)] > $kn} { set kn [llength $G($e)]; set keep $e } }
    incr nbits
    foreach e [array names G] {
      if {$e eq $keep} continue
      lassign [cp_clone $i $stages $ncl] nf last
      foreach it $G($e) { $it disconnect; $it connect $last; incr nmv }
      lappend DL2 $nf; incr ncl
    }
  }
  foreach x $DL2 { lappend DL $x }
}
puts "CP10 u_dl clone: $nbits bits drive >= 2 edges, $ncl new flip-flops (named u_dlc_<n>), $nmv hard-block pins moved to the copies"
set ok 0; set fail 0; set ms {}; set miss 0
foreach i $DL {
  set E [cp_srcs [d_net $i] 4]; foreach e [cp_sinks [qnet $i] 4] { lappend E $e }
  lassign [cp_center $i $E dl] o m mi; incr miss $mi
  if {$o} { incr ok; lappend ms $m } else { incr fail }
}
cp_rep "u_dl (u_dql -> midpoint -> hard-block inputs, bias +[expr {$MBIAS / $u}])" $ok $fail $ms; if {$miss} { puts "CP10   unplaced flip-flops among u_dl related points: $miss" }; cp_kinds dl

# ---------- 3) sel_ro / sel_ow: midpoint of the uq they drive and their source (u_dql)
set ok 0; set fail 0; set ms {}
foreach i [$blk getInsts] {
  set nm [string map {\\ {}} [$i getName]]
  if {![regexp {^sel_(ro|ow)} $nm] || ![isff $i]} continue
  set E [cp_srcs [d_net $i] 4]; foreach e [cp_sinks [qnet $i] 4] { lappend E $e }
  lassign [cp_center $i $E sel] o m mi
  if {$o} { incr ok; lappend ms $m } else { incr fail }
}
cp_rep "sel_ro / sel_ow" $ok $fail $ms
# ---------- 4) inverters / buffers follow their flip-flop (tilev10 DRY=2: INV _2282_ between uq[152] -> u_um[152] was not fixed and global placement put it off the line,
#   so repeater planning had to detour to it first and then to u_um, 3 segments with 14 stages ~2100 um, while cp10 computed the farthest uq -> u_um as 1014 um).
#   For every fixed chain flip-flop: the single-fanout INV / BUF after it (cp_tail, up to 6 levels) are fixed next to it. CP10TAIL=0 disables it.
set ntl 0; set ntf 0
if {![info exists ::env(CP10TAIL)] || $::env(CP10TAIL) != 0} {
  foreach i [$blk getInsts] {
    if {![isff $i] || [$i getPlacementStatus] ne "FIRM"} continue
    lassign [cp_tail $i] stages fnet
    lassign [instpos $i] x y
    foreach st $stages {
      if {[$st getPlacementStatus] eq "FIRM"} continue
      if {[put2 $st $x $y]} { incr ntl } else { incr ntf }
    }
  }
}
puts "CP10 inverters / buffers fixed next to their flip-flops: $ntl (failed $ntf)"
# compatibility with the check line of gate 3c in step_tile_h.sh (it expects "CHAINPLACE dn OK n / up OK n")
# dn / up both count bits where "both stages are placed" (the smaller of the two)
puts "CHAINPLACE dn OK [expr {min($okq, $okdm)}] (constant bits $nconst)"
puts "CHAINPLACE up OK [expr {min($oku, $okuq)}]"
puts "CHAINPLACE sel $ok (should be 2)"
