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
# v11 (RTL REP = 2, pins in bands, channels 70 / 90 / 50; model in pinplan.py, matches the tilev10f logs):
#   chain stages are counted back from the port (back_chain), works for REP 1 / 2:
#     downstream dn_out <- u_dm2 <- u_dm <- u_dq: u_dq against dn_in, the middle stages evenly spaced along the arc u_dq -> dn_out (1/3, 2/3).
#     upstream up_out <- u_um2 <- u_um <- uq: u_um2 against up_out; uq at the middle of its sources (up_in / hard-block outputs); u_um at the midpoint of uq and u_um2.
#     local u_dql -> u_dlm -> u_dl (cloned per edge) -> hard-block inputs: each u_dl's pin group is treated as a disk (center ps, radius r + bias = R),
#       sweep the u_dlm position m minimizing max(d(u_dql, m), per copy max((d(m, ps) + R) / 2, R)); each u_dl is placed (d(m, ps) - R) / 2 from ps toward m.
#       (pinplan / heur.py: this approximation is within 1 um of the two-level exhaustive optimum.) REP 1 (no u_dlm) as before.
#   sel cloning: in v10f sel directly drove buffers inserted by synthesis (unplaced, all counted as "?"), so no copy was made; now non-inverting buffers are followed down to the real loads before partitioning.
global blk u die XL XR YB YT RW RH RP mx0 my0 mx1 my1 CPSTEP MBIAS MBIASO MBOX MINSEP ys NR KMAX KN5 KN7 E2
set ui [$blk findInst u]; set mbb [$ui getBBox]
set mx0 [$mbb xMin]; set my0 [$mbb yMin]; set mx1 [$mbb xMax]; set my1 [$mbb yMax]
set XL [expr {$mx0 / 2}]; set XR [expr {($mx1 + [$die xMax]) / 2}]; set YB [expr {$my0 / 2}]; set YT [expr {($my1 + [$die yMax]) / 2}]
set RW [expr {$XR - $XL}]; set RH [expr {$YT - $YB}]; set RP [expr {2 * ($RW + $RH)}]
set CPSTEP [expr {int((([info exists ::env(CP10STEP)]) ? $::env(CP10STEP) : 5) * $u)}]
set MBIAS [expr {int((([info exists ::env(CP10MB)]) ? $::env(CP10MB) : 300) * $u)}]
# v11c: hard-block outputs also get a bias (tilev11 signoff: hard block -> uq 2 paths -58 ps; hard-block outputs launch only after the hard block's internal clock (1.2 ~ 1.7 ns late), so this side is tighter than the up_in side)
set MBIASO [expr {int((([info exists ::env(CP10MBO)]) ? $::env(CP10MBO) : 0) * $u)}]
# v11g: minimum spacing between adjacent stages of the local chain (tilev11e SS internal hold -89 / 176 paths, 169 of them u_dql -> u_dlm / u_dlm -> u_dl placed side by side:
#   almost no data delay, so they fail once SS clock skew is amplified; 100 um apart adds about 100 ps of data delay, no post-route ECO needed any more)
set MINSEP [expr {int((([info exists ::env(CP10MINSEP)]) ? $::env(CP10MINSEP) : 0) * $u)}]
# v12b: extra bias for individual hard-block output pins (CP10MBOX = "pin:um pin:um ..."). The only setup violation in tilev12 signoff: u/ow_we -> uq[278] -75 ps
#   (hard-block clk -> ow_we alone takes 2041 ps, much later than other outputs; then 5 repeater stages ~480 ps to reach uq[278]). It was also the worst every time (v11e / v11f -9.4 / v11g +16).
#   Moving uq[278] d um toward the hard block: the hard-block side gains ~0.66 d ps, the up_in side loses the same (up pair +258) -> 250 um gives about +90 on each side.
array set MBOX {}
foreach kv [expr {[info exists ::env(CP10MBOX)] ? $::env(CP10MBOX) : ""}] { lassign [split $kv :] pn um; set MBOX($pn) [expr {int($um * $u)}] }
set mbs {}; foreach k [array names MBOX] { lappend mbs "$k +[expr {$MBOX($k) / $u}] um" }
puts "CP10 extra bias for individual hard-block outputs (CP10MBOX): [expr {[llength $mbs] ? [join $mbs {, }] : {none}}]"
puts "CP10 hard-block output bias [expr {$MBIASO / $u}] um (CP10MBO), minimum spacing between adjacent local-chain stages [expr {$MINSEP / $u}] um (CP10MINSEP)"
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
  global MBIAS MBIASO MBOX
  lassign $e k o
  switch $k {
    P { lassign [btpos $o] x y; return [list [ring_s $x $y] 0] }
    M { lassign [pinpos $o] x y; set b [expr {[$o isInputSignal] ? $MBIAS : $MBIASO}]
        set pn [[$o getMTerm] getName]; if {![$o isInputSignal] && [info exists MBOX($pn)]} { incr b $MBOX($pn) }
        return [list [ring_s $x $y] $b] }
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

# ---------- 1) the port stage: count the whole chain back from the output port (v11); the stage at the port end sits against the port
proc back_chain {net} {
  set L {}; set f [back_ff $net]
  while {$f ne "" && [llength $L] < 4} { lappend L $f; set f [back_ff [d_net $f]] }
  return $L
}
# walk from sa toward sb along the shorter arc by fraction f (0 ~ 1), return integer s
proc arc_pt {sa sb f} {
  global RP
  set d [expr {($sb - $sa) % $RP}]
  if {$d <= $RP / 2} { set v [expr {$sa + $f * $d}] } else { set v [expr {$sa - $f * ($RP - $d)}] }
  return [expr {int(round($v)) % $RP}]
}
proc inst_s {i} { lassign [instpos $i] x y; return [ring_s $x $y] }
proc bt_s {t} { lassign [btpos $t] x y; return [ring_s $x $y] }
set DMC {}; set UMC {}; set UQ {}; set okq 0; set oku 0; set f1 0; set nconst 0; set NDM 0; set NUM 0
foreach t [$blk getBTerms] {
  set nm [$t getName]
  if {[regexp {^dn_out\[(\d+)\]$} $nm]} { set dir dn } elseif {[regexp {^up_out\[(\d+)\]$} $nm]} { set dir up } else continue
  set C [back_chain [$t getNet]]
  if {[llength $C] == 0} {
    set it [drv_it [$t getNet]]
    if {$it ne "" && [regexp {^TIE} [[[$it getInst] getMaster] getName]]} { incr nconst } else { incr f1 }
    continue
  }
  if {[llength $C] < 2} { incr f1; continue }
  set pb [[lindex [$t getBPins] 0] getBBox]; set y [expr {([$pb yMin] + [$pb yMax]) / 2}]
  if {$dir eq "dn"} {
    # C = {driver of dn_out ... u_dq}: the last one (u_dq) against dn_in (same y as dn_out; pins aligned in pairs); middle stages spaced evenly in 2)
    if {[put2 [lindex $C end] $XL $y]} { incr okq } else { incr f1 }
    lappend DMC [list $t $C]; if {[llength $C] - 1 > $NDM} { set NDM [expr {[llength $C] - 1}] }
  } else {
    # C = {u_um2 u_um uq} (REP 2) / {u_um uq} (REP 1): the first against up_out; uq takes the middle in 2); the middle one (u_um) goes to the midpoint after uq is placed
    if {[put2 [lindex $C 0] $XL $y]} { incr oku } else { incr f1 }
    lappend UQ [lindex $C end]; lappend UMC $C; if {[llength $C] - 1 > $NUM} { set NUM [expr {[llength $C] - 1}] }
  }
}
puts "CP10 against ports: u_dq $okq, u_um $oku (constant bits $nconst, failed $f1); chain length downstream [expr {$NDM + 1}] / upstream [expr {$NUM + 1}] stages (REP 2 should be 3 / 3, REP 1 2 / 2)"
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
set ok 0; set fail 0; set ms {}
foreach x $DMC {
  lassign $x t C
  set n [llength $C]; set q [lindex $C end]
  if {[$q getPlacementStatus] ni {FIRM LOCKED}} { incr fail; continue }
  set sq [inst_s $q]; set st [bt_s $t]; set d [rd $sq $st]
  # C = {c0 (drives dn_out) ... q (u_dq)}: stage i counted from q toward the port goes at arc fraction i / n (REP 2: u_dm 1/3, u_dm2 2/3; REP 1: u_dm 1/2)
  set okc 1
  for {set i 1} {$i < $n} {incr i} {
    lassign [ring_xy [arc_pt $sq $st [expr {double($i) / $n}]]] x y
    if {![put2 [lindex $C [expr {$n - 1 - $i}]] $x $y]} { set okc 0 }
  }
  if {$okc} { incr ok; lappend ms [expr {int($d / $n)}] } else { incr fail }
}
set okdm $ok; cp_rep "u_dm (u_dq -> $NDM repeater stages spaced evenly along the arc -> dn_out)" $ok $fail $ms
set ok 0; set fail 0; set ms {}; set miss 0; set nm_src {}
foreach i $UQ {
  set E [cp_srcs [d_net $i] 6]; foreach e [cp_sinks [qnet $i] 4] { lappend E $e }
  # select registers sel_ro / sel_ow are not placed yet and do not count (anchor returns "")
  lassign [cp_center $i $E uq] o m mi; incr miss $mi
  if {$o} { incr ok; lappend ms $m } else { incr fail }
}
set okuq $ok; cp_rep "uq (up_in / hard-block outputs -> midpoint -> u_um)" $ok $fail $ms; if {$miss} { puts "CP10   unplaced flip-flops among uq related points: $miss (should be mainly sel_ro / sel_ow)" }; cp_kinds uq
# v11: middle upstream stages (u_um for REP 2): spaced evenly along the arc between uq and the port stage
set okum 0; set fail 0; set ms {}
foreach C $UMC {
  set n [llength $C]; if {$n < 3} { incr okum; continue }
  set p [lindex $C 0]; set q [lindex $C end]
  if {[$q getPlacementStatus] ni {FIRM LOCKED} || [$p getPlacementStatus] ni {FIRM LOCKED}} { incr fail; continue }
  set sq [inst_s $q]; set sp [inst_s $p]; set d [rd $sq $sp]; set okc 1
  for {set i 1} {$i < $n - 1} {incr i} {
    lassign [ring_xy [arc_pt $sq $sp [expr {double($i) / ($n - 1)}]]] x y
    if {![put2 [lindex $C [expr {$n - 1 - $i}]] $x $y]} { set okc 0 }
  }
  if {$okc} { incr okum; lappend ms [expr {int($d / ($n - 1))}] } else { incr fail }
}
if {$NUM >= 2} { cp_rep "u_um (uq -> midpoint -> u_um2)" $okum $fail $ms }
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
proc cp_clone {ff stages k {pfx u_dlc}} {
  global blk
  set nf [odb::dbInst_create $blk [$ff getMaster] "${pfx}_$k"]
  set prev ""
  foreach it [$ff getITerms] {
    set mt [$it getMTerm]; set nm [$mt getName]; set ci [$nf findITerm $nm]
    if {[$it isInputSignal] || [$mt getSigType] eq "CLOCK"} { set n [$it getNet]; if {$n ne "NULL" && $n ne ""} { $ci connect $n } }
    if {[$it isOutputSignal]} { set prev [odb::dbNet_create $blk "${pfx}n_${k}_0"]; $ci connect $prev }
  }
  set j 0
  foreach st $stages {
    incr j
    set ns [odb::dbInst_create $blk [$st getMaster] "${pfx}_${k}_s$j"]
    foreach it [$ns getITerms] {
      if {[$it isInputSignal]} { $it connect $prev } elseif {[$it isOutputSignal]} { set prev [odb::dbNet_create $blk "${pfx}n_${k}_$j"]; $it connect $prev }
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
# v11: u_dl's D comes from u_dlm (REP 2) -> u_dlm is placed together with the u_dl copies it drives (disk approximation, see file header); otherwise (REP 1) midpoint as before
array unset GRP; array set GRP {}; set NOG {}
foreach i $DL {
  set src [back_ff [d_net $i]]
  if {$src ne "" && [regexp {u_dlm} [string map {\\ {}} [$src getName]]]} { lappend GRP($src) $i } else { lappend NOG $i }
}
if {[array size GRP] > 0} {
  set okm 0; set failm 0; set okl 0; set faill 0; set msr {}; set pmax 0; set nopin 0; set nsep 0
  foreach mf [array names GRP] {
    set qf [back_ff [d_net $mf]]
    if {$qf eq "" || [$qf getPlacementStatus] ni {FIRM LOCKED}} { incr failm; continue }
    set sq [inst_s $qf]
    set GL {}
    foreach i $GRP($mf) {
      set A {}; foreach e [cp_sinks [qnet $i] 4] { if {[lindex $e 0] eq "M"} { lappend A [list [ring_s {*}[pinpos [lindex $e 1]]] 0] } }
      if {[llength $A] == 0} { incr nopin; lappend GL [list $i -1 0 {}]; continue }
      lassign [best_s $A] ps r
      lappend GL [list $i $ps [expr {$r + $MBIAS}] $A]
    }
    set bm -1; set bs 0
    for {set s 0} {$s < $RP} {incr s $CPSTEP} {
      set c [rd $s $sq]; if {$c < $MINSEP} continue
      foreach g $GL { lassign $g i ps R; if {$ps < 0} continue; set v [expr {([rd $s $ps] + $R) / 2.0}]; if {$v < $R} { set v $R }; if {$v > $c} { set c $v } }
      if {$bm < 0 || $c < $bm} { set bm $c; set bs $s }
    }
    lassign [ring_xy $bs] x y
    if {[put2 $mf $x $y]} { incr okm; lappend msr [rd $sq $bs] } else { incr failm }
    foreach g $GL {
      lassign $g i ps R A
      if {$ps < 0} { set sc $bs } else {
        set d [rd $bs $ps]; set xx [expr {($d - $R) / 2.0}]; if {$xx < 0} { set xx 0 }
        set sc [expr {$d > 0 ? [arc_pt $ps $bs [expr {$xx / $d}]] : $ps}]
        if {[rd $bs $sc] < $MINSEP} { set sc [expr {$d > $MINSEP ? [arc_pt $ps $bs [expr {double($d - $MINSEP) / $d}]] : $ps}]; incr nsep }
        foreach a $A { set pd [rd $sc [lindex $a 0]]; if {$pd > $pmax} { set pmax $pd } }
      }
      lassign [ring_xy $sc] x y
      if {[put2 $i $x $y]} { incr okl; lappend msr [rd $bs $sc] } else { incr faill }
    }
  }
  cp_rep "u_dlm + u_dl (u_dql -> u_dlm -> each u_dl copy, register to register)" [expr {$okm + $okl}] [expr {$failm + $faill}] $msr
  puts "CP10   u_dl copies pushed toward their pins to stay >= [expr {$MINSEP / $u}] um from u_dlm: $nsep"
  puts "CP10   u_dlm placed $okm (failed $failm), u_dl (incl. copies) placed $okl (failed $faill, not connected to the hard block $nopin); farthest to a hard-block input [format %.0f [expr {$pmax / $u}]] um (bias +[expr {$MBIAS / $u}])"
  set DL $NOG
}
set ok 0; set fail 0; set ms {}; set miss 0
foreach i $DL {
  set E [cp_srcs [d_net $i] 4]; foreach e [cp_sinks [qnet $i] 4] { lappend E $e }
  lassign [cp_center $i $E dl] o m mi; incr miss $mi
  if {$o} { incr ok; lappend ms $m } else { incr fail }
}
if {[llength $DL] > 0} { cp_rep "u_dl (u_dql -> midpoint -> hard-block inputs, bias +[expr {$MBIAS / $u}])" $ok $fail $ms; if {$miss} { puts "CP10   unplaced flip-flops among u_dl related points: $miss" }; cp_kinds dl }

# ---------- 3a) select gates in front of uq fixed next to uq (tilev10d gate 4: sel_ow -> uq[269] -185 ps; data first went to the unfixed select gate AND2 _3019_
#   (global placement put it between up_in / hard-block outputs / sel), then was routed back to uq, ~1800 um in total; the up pair -128 was also an up_in -> select gate -> uq detour).
#   For each uq: going back from D, single-fanout combinational gates (output drives only one input pin), up to 4 levels, are all put2 next to uq. CP10UQG=0 disables it.
proc cp_singlefo {i} {
  foreach it [$i getITerms] {
    if {![$it isOutputSignal]} continue
    set n [$it getNet]; if {$n eq "NULL"} { return 0 }
    if {[llength [$n getBTerms]] > 0} { return 0 }
    set k 0; foreach j [$n getITerms] { if {[$j isInputSignal]} { incr k } }
    return [expr {$k == 1}]
  }
  return 0
}
proc cp_fanin {net depth} {
  set out {}
  if {$depth <= 0 || $net eq "" || $net eq "NULL"} { return $out }
  foreach it [$net getITerms] {
    if {![$it isOutputSignal]} continue
    set i [$it getInst]; set m [$i getMaster]
    if {[$m isBlock] || [isff $i] || [regexp {^TIE} [$m getName]]} { return $out }
    if {![cp_singlefo $i]} { return $out }
    lappend out $i
    foreach j [$i getITerms] { if {[$j isInputSignal]} { lappend out {*}[cp_fanin [$j getNet] [expr {$depth - 1}]] } }
    return $out
  }
  return $out
}
set nug 0; set nugf 0
if {![info exists ::env(CP10UQG)] || $::env(CP10UQG) != 0} {
  foreach i $UQ {
    if {[$i getPlacementStatus] ne "FIRM"} continue
    lassign [instpos $i] x y
    foreach g [cp_fanin [d_net $i] 4] {
      if {[$g getPlacementStatus] eq "FIRM"} continue
      if {[put2 $g $x $y]} { incr nug } else { incr nugf }
    }
  }
}
puts "CP10 select gates in front of uq fixed next to uq: $nug (failed $nugf)"
# ---------- 3b) sel_ro / sel_ow cloned per region (one copy per channel band of uq), each copy at the center of its uq group (sinks only: source u_dql -> compare -> sel
#   is a full cycle, wire length is not a concern; sinks must be on the same clock branch as uq -- in tilev10d sel_ow was on the L branch of the left channel and uq in the channel band, skew 166 ps). CP10SELC=0 disables it.
proc cp_reg {x y} {
  global mx0 my0 mx1 my1
  if {$x < $mx0} { return L }; if {$x > $mx1} { return R }; if {$y < $my0} { return B }; if {$y > $my1} { return T }; return M
}
# v11: follow non-inverting buffers (BUF / HB) down and collect the real load pins (v10f: sel directly drove 8 / 5 buffers inserted by synthesis, all "?")
proc sel_leaves {net depth} {
  set out {}
  if {$net eq "" || $net eq "NULL"} { return $out }
  foreach it [$net getITerms] {
    if {![$it isInputSignal]} continue
    set gi [$it getInst]; set mn [[$gi getMaster] getName]
    if {$depth > 0 && ![[$gi getMaster] isBlock] && [regexp {^(BUF|HB)} $mn]} { lappend out {*}[sel_leaves [qnet $gi] [expr {$depth - 1}]] } else { lappend out $it }
  }
  return $out
}
set SEL {}; set nsc 0; set nsm 0
foreach i [$blk getInsts] {
  set nm [string map {\\ {}} [$i getName]]
  if {[regexp {^sel_(ro|ow)} $nm] && [isff $i]} { lappend SEL $i }
}
set SEL2 {}
if {![info exists ::env(CP10SELC)] || $::env(CP10SELC) != 0} {
  foreach i $SEL {
    lassign [cp_tail $i] stages fnet
    if {$fnet eq "" || $fnet eq "NULL"} continue
    array unset G; array set G {}
    foreach it [sel_leaves $fnet 8] {
      set gi [$it getInst]
      if {[$gi getPlacementStatus] ni {FIRM LOCKED}} { set r ? } else { lassign [instpos $gi] gx gy; set r [cp_reg $gx $gy] }
      lappend G($r) $it
    }
    set keep ""; set kn -1
    foreach e [array names G] { if {$e ne "?" && [llength $G($e)] > $kn} { set kn [llength $G($e)]; set keep $e } }
    set o "CP10 [$i getName] fanout by region:"; foreach e [lsort [array names G]] { append o " $e [llength $G($e)]" }; puts $o
    foreach e [array names G] {
      if {$e eq $keep || $e eq "?" || [llength $G($e)] < 4} continue
      lassign [cp_clone $i $stages $nsc u_selc] nf last
      foreach it $G($e) { $it disconnect; $it connect $last; incr nsm }
      lappend SEL2 $nf; incr nsc
    }
  }
}
foreach x $SEL2 { lappend SEL $x }
puts "CP10 sel clone: $nsc new (named u_selc_<n>), $nsm loads moved"
set ok 0; set fail 0; set ms {}
foreach i $SEL {
  set E [cp_sinks [qnet $i] 4]
  lassign [cp_center $i $E sel] o m mi
  if {$o} { incr ok; lappend ms $m } else { incr fail }
}
cp_rep "sel_ro / sel_ow (incl. copies, placed by sinks uq only)" $ok $fail $ms
# ---------- 3c) v11c: bits of u_dlm that do not go into u_dl (oblk / owb -> compare -> sel_ro / sel_ow; we / blk / sel / st / mask -> decode) were placed by nobody,
#   so global placement put them anywhere (tilev11 signoff worst: u_dlm[679] -> sel_ro -96, u_dlm[516] -> sel_ow -54: u_dql at bottom-left, sel in the top channel).
#   Place them at the midpoint of the source (u_dql) and the fixed sinks (sel registers); bits with no fixed sinks (decode only) go against u_dql.
#   v11d: place only bits "with a fixed register among the sinks" (feeding sel); bits that only feed decode are not placed (v11c put them next to u_dql and the paths were too short:
#   the only 2 hold violations in tilev11c signoff, u_dql -> u_dlm -2.8, were here; tilev11b did not place these bits, hold +28.9).
set okx 0; set fx 0; set msx {}; set mix 0; set nskip 0
foreach i [$blk getInsts] {
  if {![isff $i] || [$i getPlacementStatus] in {FIRM LOCKED}} continue
  if {![regexp {u_dlm} [string map {\\ {}} [$i getName]]]} continue
  set E [cp_srcs [d_net $i] 4]; set hasfix 0
  foreach e [cp_sinks [qnet $i] 6] { lappend E $e; if {[lindex $e 0] eq "F" && [[lindex $e 1] getPlacementStatus] in {FIRM LOCKED}} { set hasfix 1 } }
  if {!$hasfix} { incr nskip; continue }
  lassign [cp_center $i $E dlmx] o m mi; incr mix $mi
  if {$o} { incr okx; lappend msx $m } else { incr fx }
}
cp_rep "u_dlm other bits (u_dql -> midpoint -> sel)" $okx $fx $msx; puts "CP10   u_dlm other bits that only feed decode, not placed: $nskip"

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
puts "CHAINPLACE up OK [expr {min($oku, $okuq, $okum)}]"
puts "CHAINPLACE sel $ok (should be 2 + $nsc copies)"
