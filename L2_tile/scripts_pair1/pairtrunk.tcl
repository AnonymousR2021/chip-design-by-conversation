# 2-tile clock trunk (sourced in the pre-CTS hook PRE_CTS_TCL). Modeled on the tile's clktrunk10.tcl:
#   clk pin (bottom edge, centered between the two tiles' clk pins) -> ctrunk_p -> ctrunk_0 (root, center line of the bottom channel)
#     -> two tile branches: one BUFx24 stage every STEP um along the bottom channel, to directly below the tile clk pin -> ctrunk_t<k> drives the tile clk pin directly (CTS may not touch it)
#        both branches equally long (root in the middle) -> tile0 / tile1 skew should be close to 0 (budget: tile1 later than tile0 by -222 ~ +31 ps)
#     -> cluster-head branch: along the bottom channel to the cluster-head area -> [PAIR_TDLY stages of BUFx4 delay] -> ctrunk_H -> clk_H (all flip-flops; CTS builds the tree only under clk_H)
#        the cluster-head flip-flops' clock must be later than the tile clk pin by about the tile's internal latency (tile signoff uses TLAT = 1400), otherwise cluster head <-> tile0 cannot close in one cycle.
#   Prints "PAIRTRUNK ...".
proc pairtrunk_run {} {
  set TDLY [expr {[info exists ::env(PAIR_TDLY)] ? $::env(PAIR_TDLY) : 0}]
  set db [ord::get_db]; set blk [ord::get_db_block]
  set u [expr {double([[$db getTech] getDbUnitsPerMicron])}]
  set mB [$db findMaster BUFx24_ASAP7_75t_R]; set mD [$db findMaster BUFx4_ASAP7_75t_R]
  if {$mB eq "NULL" || $mD eq "NULL"} { puts "PAIRTRUNK_FAIL BUFx24 / BUFx4 not found"; return }
  set clk [[$blk findBTerm clk] getNet]
  set STEP [expr {int(((([info exists ::env(CKSTEP)]) ? $::env(CKSTEP) : 133)) * $u)}]
  proc mk {blk m name x y} { set i [odb::dbInst_create $blk $m $name]; $i setLocation $x $y; $i setPlacementStatus PLACED; return $i }
  proc pin {i name} { foreach it [$i getITerms] { if {[[$it getMTerm] getName] eq $name} { return $it } }; return "" }
  proc stage {blk m name x y src} {
    set i [mk $blk $m $name $x $y]; [pin $i A] connect $src
    set n [odb::dbNet_create $blk "${name}_n"]; $n setSigType CLOCK; [pin $i Y] connect $n; return $n
  }
  proc walk {blk m pfx x0 y x1 src STEP} {
    set n $src; set k 0; set L [expr {abs($x1 - $x0)}]; set d $STEP
    while {$d < $L} { set n [stage $blk $m "${pfx}$k" [expr {$x0 + ($x1 > $x0 ? $d : -$d)}] $y $n]; incr k; incr d $STEP }
    return [list $n $k]
  }
  # tile instances (master = npu_tile), sorted by x; their clk pins
  set T {}
  foreach i [$blk getInsts] { if {[[$i getMaster] getName] eq "npu_tile"} { lappend T [list [[$i getBBox] xMin] $i] } }
  set T [lsort -integer -index 0 $T]
  if {[llength $T] != 2} { puts "PAIRTRUNK_FAIL [llength $T] tile instances (should be 2)"; return }
  set TP {}
  foreach t $T {
    set i [lindex $t 1]; set it [$i findITerm clk]
    if {$it eq "NULL" || $it eq ""} { puts "PAIRTRUNK_FAIL [$i getName] has no clk pin"; return }
    set b [$it getBBox]; lappend TP [list $i $it [expr {([$b xMin] + [$b xMax]) / 2}] [$b yMin]]
  }
  set yT [[[lindex [lindex $T 0] 1] getBBox] yMin]          ;# bottom edge of the tiles
  set yB [expr {int($yT / 2)}]                               ;# center line of the bottom channel
  set dy [expr {int(0.27 * $u)}]
  set xm [expr {([lindex [lindex $TP 0] 2] + [lindex [lindex $TP 1] 2]) / 2}]
  set src [stage $blk $mB ctrunk_p $xm [expr {$yB - 4 * $dy}] $clk]
  set n0 [stage $blk $mB ctrunk_0 $xm $yB $src]
  set msg {}
  # the two tile branches
  set k 0
  foreach tp $TP {
    lassign $tp i it px py
    $it disconnect
    lassign [walk $blk $mB "ctrunk_t${k}_" $xm $yB $px $n0 $STEP] n ns
    set b [mk $blk $mB "ctrunk_t$k" $px [expr {$yB + 2 * $dy}]]; [pin $b A] connect $n
    set ln [odb::dbNet_create $blk "clk_T$k"]; $ln setSigType CLOCK; [pin $b Y] connect $ln; $it connect $ln
    lappend msg "tile$k [$i getName] clk x [format %.1f [expr {$px / $u}]] um: trunk $ns stages + 1 driver stage"
    incr k
  }
  # cluster-head branch: all clock pins on clk other than the tiles
  set H {}; set xs {}
  foreach it [$clk getITerms] {
    set i [$it getInst]; if {[string match "ctrunk_*" [$i getName]]} continue
    lappend H $it; set b [$i getBBox]; lappend xs [expr {([$b xMin] + [$b xMax]) / 2}]
  }
  if {[llength $H] == 0} { puts "PAIRTRUNK_FAIL cluster head has no clock pins"; return }
  # pair6: the FIFO gets its own clock branch clk_F (pair5 diagnosis: the FIFO hung on clk_H; fq clocks within 60 x 5.4 um differed by 400 ~ 550 ps and were late (SS 2,162 ~ 2,711),
  #   hold repair inserted 27 ~ 35 buffer stages on the shared mr_* segment and setup was used up). Window (back-calculated with hold buffers removed): FIFO clock SS 1,076 ~ about 2,050 ps, middle about 1,560.
  #   Hung on clk_F: those named fq / fcnt / fwp / frp / k_cr, plus other flip-flops within 30 um outside the FIFO box after placement (names printed).
  set FD [expr {[info exists ::env(PAIR_FDLY)] ? $::env(PAIR_FDLY) : 0}]
  set F {}; set Hk {}; set xs2 {}; set nfn 0; set fextra {}
  if {[info exists ::env(FIFO_X0)]} {
    set fx0 [expr {int(($::env(FIFO_X0) - 30) * $u)}]; set fx1 [expr {int(($::env(FIFO_X1) + 30) * $u)}]; set fy1 [expr {int(($::env(FIFO_Y0) + 36) * $u)}]
  } else { set fx0 1; set fx1 0; set fy1 0 }
  foreach it $H {
    set i [$it getInst]; set nm [$i getName]; set b [$i getBBox]
    set cx [expr {([$b xMin] + [$b xMax]) / 2}]; set cy [expr {([$b yMin] + [$b yMax]) / 2}]
    set isk [regexp {\.k_cr\$} $nm]
    set named [regexp {\.(fq|fcnt|fwp|frp)\\?\[} $nm]
    # pair7: k_cr is also on clk_F. In pair6 k_cr was the only register on clk_H in the FIFO area (x 341): CTS moved ctrunk_H next to it to drive only it,
    #   and made a copy clone_1_ctrunk_H at (48, 495) to drive the whole cluster-head tree; the cluster-head clock became about 730 ps late (SS 2,933; pair5 about 2,200).
    #   With k_cr on the same clock branch as the FIFO, the only cross-branch path left is one bit k_cr -> tile0 dn_in (hold fixed by repair, setup has about +600 to spare).
    if {$isk} { set named 1 }
    set near [expr {$cx >= $fx0 && $cx <= $fx1 && $cy <= $fy1}]
    if {$named || $near} { lappend F $it; if {$named} { incr nfn } else { lappend fextra $nm } } else { lappend Hk $it; lappend xs2 $cx }
  }
  if {[llength $F] > 0} { set H $Hk; set xs $xs2 }
  set xs [lsort -integer $xs]; set xh [lindex $xs [expr {[llength $xs] / 2}]]
  set xh [expr {min($xh, [lindex [lindex $TP 0] 2] - int(20 * $u))}]
  lassign [walk $blk $mB "ctrunk_h" $xm [expr {$yB - 2 * $dy}] $xh $n0 $STEP] n ns
  for {set j 0} {$j < $TDLY} {incr j} {
    set n [stage $blk $mD "ctrunk_hd$j" [expr {$xh + ($j % 20) * int(0.6 * $u)}] [expr {$yB + (4 + 2 * ($j / 20)) * $dy}] $n]
  }
  set b [mk $blk $mB "ctrunk_H" $xh [expr {$yB + 2 * $dy}]]; [pin $b A] connect $n
  set ln [odb::dbNet_create $blk "clk_H"]; $ln setSigType CLOCK; [pin $b Y] connect $ln
  foreach it $H { $it disconnect; $it connect $ln }
  lappend msg "cluster head [llength $H] clock pins: trunk $ns stages + $TDLY BUFx4 delay stages + 1 driver stage, leaf root x [format %.0f [expr {$xh / $u}]] um"
  if {[llength $F] > 0} {
    set xf [expr {($fx0 + $fx1) / 2}]
    lassign [walk $blk $mB "ctrunk_f" $xm [expr {$yB - 6 * $dy}] $xf $n0 $STEP] n nsf
    for {set j 0} {$j < $FD} {incr j} {
      set n [stage $blk $mD "ctrunk_fd$j" [expr {$xf + ($j % 20) * int(0.6 * $u)}] [expr {$yB - (8 + 2 * ($j / 20)) * $dy}] $n]
    }
    set b [mk $blk $mB "ctrunk_F" $xf [expr {$yB - 14 * $dy}]]; [pin $b A] connect $n
    set lf [odb::dbNet_create $blk "clk_F"]; $lf setSigType CLOCK; [pin $b Y] connect $lf
    foreach it $F { $it disconnect; $it connect $lf }
    lappend msg "FIFO [llength $F] clock pins (by name $nfn, by position [llength $fextra]: [lrange $fextra 0 9]): trunk $nsf stages + $FD BUFx4 delay stages + 1 driver stage, root x [format %.0f [expr {$xf / $u}]] um"
  } else { lappend msg "FIFO clock pins 0 (clk_F not built) <<<" }
  # pair5: trunk not dont_touch. pair4 had it set, and CTS's -repair_clock_nets stopped with RSZ-3006 on ctrunk_hd27_n (same as tile smoke14).
  # pair7: clone_*ctrunk_H is not repair_timing's gate cloning (it still appeared in pair6 with -skip_gate_cloning) but TritonCTS's "clock-gate cloning":
  #   a cell driving a clock net in -clk_nets is treated as a clock gate unless it is fixed (rtl_buddy PR #1092: "clones the instance driving a clock net
  #   as a clock gate unless it is fixed"). So ctrunk_H / ctrunk_F are first legalized (same padding + detailed_placement_helper as cts.tcl),
  #   then set FIRM. Fixed only after legalization, so they do not sit on a tapcell like pair5's FIFO.
  set nck 0; foreach i [$blk getInsts] { if {[string match "ctrunk*" [$i getName]]} { incr nck } }
  if {[info exists ::env(CELL_PAD_IN_SITES_DETAIL_PLACEMENT)]} {
    catch {set_placement_padding -global -left $::env(CELL_PAD_IN_SITES_DETAIL_PLACEMENT) -right $::env(CELL_PAD_IN_SITES_DETAIL_PLACEMENT)}
  }
  set dpm "detailed_placement_helper"
  if {[catch {detailed_placement_helper -quiet} e1]} { set dpm "detailed_placement ($e1)"; if {[catch {detailed_placement} e2]} { set dpm "legalization failed ($e2) <<<" } }
  set nfx 0
  foreach nm {ctrunk_H ctrunk_F} { set i [$blk findInst $nm]; if {$i ne "NULL"} { $i setPlacementStatus FIRM; incr nfx } }
  lappend msg "trunk buffers $nck (not dont_touch); legalization: $dpm; fixed (FIRM, against CTS clock-gate cloning) $nfx buffers"
  puts "PAIRTRUNK root ([format %.1f [expr {$xm / $u}]], [format %.1f [expr {$yB / $u}]]) um, [expr {$STEP / $u}] um per stage; [join $msg {; }]"
}
pairtrunk_run
