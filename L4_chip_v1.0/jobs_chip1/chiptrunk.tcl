# chip clock trunk (sourced in the pre-CTS hook PRE_CTS_TCL). v2 (12-10, plan A+, confirmed by user).
# v4 (12-12, confirmed by user): each trunk stage changed from BUFx24 to the inverter INVx13 (CKCELL can change it). Reason (measured by ckexp 37032710/37053819, 133 um per stage):
#   BUFx24 rise / fall differ per stage by SS 5.8 (global route) / 6.2 ps (RCX signoff) -> an all-non-inverting trunk of 98 ~ 180 stages accumulates 0.6 ~ 1.1 ns of duty-cycle distortion,
#   plus the core's own 355 ps (ETM: rise 2753.7 / fall 3109.1), so at SS the clock low phase (714.5 ps) would be eaten up;
#   INVx13 swaps edges every stage so the errors cancel pair by pair: rise / fall difference 0.4 (global route) / 0.1 ps (RCX). Per stage RCX SS 34.85 / FF 23.57 ps.
#   Polarity: every stage inverts -> the inversion count of every branch (port -> core clk / glue leaf) must be even. After building, count back from every leaf;
#   if the glue is odd, insert one stage before the glue tree root gtrunk_0 (flipping all glue together); if the cores are odd, insert one stage before each ctrunk_t<k>; count again afterwards, FAIL if not all even.
#   Core branch (as in v1; 36757018 measured 8-core clk arrival SS 7979 / FF 5590, difference 0):
#     chip clk port -> ctrunk_p -> along x = XV to the root ctrunk_0 -> vertical symmetric binary tree (one BUFx24 stage every STEP um) -> leaf k (entrance of channel k)
#     -> horizontally along the channel to the clk pin of core k -> ctrunk_t<k>.
#   Glue branch v2 (v1 used delay chains of 214 / 196 BUFx4 stages -> 36757018 gate 4 failed: BUFx4 SS/FF per stage 31.6 / 16.1 ps (ratio 1.96),
#     core trunk BUFx24 + 133 um per stage 84.9 / 58.4 ps (ratio 1.45); the two corners track differently, glue -> core FF hold -1.8 ns, and adding/removing stages cannot satisfy both ends):
#     Industry practice -- two clock paths that must align use the same cells and the same wires: the whole glue clock is built from "BUFx24 + STEP um wire":
#     root output -> serpentine delay of GD stages (gtrunk_s<j>, running up and down in the glue area, STEP um per stage) -> glue tree root gtrunk_0
#     -> a vertical symmetric binary tree identical to the cores' one (same proc, same 8 leaves, leaf y = glue center of core k) -> gtrunk_L<k> -> clk_G<k>
#     center branch (s1 / center registers): starts from the glue tree root with exactly the same stage count as the leaves (long-wire stages and short fork stages counted separately), folded back near the center -> gtrunk_LM -> clk_GM.
#     So all glue groups have the same clock structure (glue <-> glue aligned in every corner), and the glue -> core offset = serpentine GD stages - core horizontal trunk, scaling by the same ratio in both corners.
#     GD is set from the measured windows of both corners (default 95; 36757018 data: I7 feasible 92 ~ 98); gate 4 gives the adjustment computed for both corners together.
#   Grouping: glue registers with K[k]. in their names (u_s2 / u_loc / u_r / u_m / u_cr / u_cm) -> G<k>; the rest (s1 / o_rdata / busy / done / cst / cgcnt) -> GM.
#   CTS builds subtrees under each of clk_G0 ~ 7 / clk_GM (CTS_ARGS -clk_nets). The 9 glue leaf drivers are legalized and then FIRM (against TritonCTS cloning).
#   Trunk NDR (2x spacing) + clock transition limit 100 ps as in v1. Prints "CHIPTRUNK ..." (for gate 4 / smoke tests).
#   v5 (12-12 late, chip1o): the root cause of 37063218 CTS-0056 was ORFS's repair_clock_inverters cloning every inverter of the trunk (see the note at the end of this file);
#     at the end of the hook it is replaced by a no-op. Trunk structure / stage count / polarity / NDR identical to v4 (v4 smoke 37059983 passed).
#   v6 (12-13, chip1q, confirmed by user): trunk cells changed from all INVx13 to "BUFx24 + one INVx13 every CKPER (default 8) stages". Reason (all measured):
#     37116155 diagnosis: glue s3 -> core SS setup -349 / hold -283 violated at the same time; breaking down the full clock report, the trunk's per-stage "late / early" ratio within one corner was about 1.14,
#     the glue + core branches do not share about 276 stages, and the late-early difference accumulated to about 1.4 ns (CRPR recovers only 125 ps). 37144509 (ckexp): the difference is in the load capacitance -- report_dcalc far-end capacitance
#     early / late differ by 2.16 (global route) / 2.20 fF (RCX), exactly the width of the asap7 INVx13 input capacitance range 4.74 ~ 6.93 fF (BUFx24 only 1.60 ~ 2.19);
#     it remains under RCX (late-early per stage INVx13 4.69 ps, BUFx24 1.37). 37155740 (ckexp2, same 133 um / NDR): "BUFx24 with 1 INVx13 every 8 stages" late-early per stage
#     1.76 ps (RCX SS), duty-cycle distortion over the whole 39 stages +59 (SS) / +24 (FF) ps; pure BUFx24 is -257 ps.
#     Method: each stage's cell is chosen by "depth d counted from the clk port": INVx13 when d % CKPER == CKPER - 1, otherwise BUFx24. All branches use the same cell at the same depth,
#     so the duty-cycle distortion on every path stays within the amount of +- 7 BUF stages (about +- 50 ps, cancelling every two periods) and does not accumulate with path length.
#     Polarity: the inversion count of each path = number of INVs on it; if not all even, insert one stage as in v4 (an INV). CKPER=1 is v5 (all INVx13).
#     Serpentine delay GD default 128 (step_chip.sh passes CHIP_GD): computed from the per-core clocks of 37116155 + the per-stage data of ckexp2, so SS / FF setup and hold all keep margin under RCX signoff.
proc chiptrunk_run {} {
  set GD [expr {[info exists ::env(CHIP_GD)] ? $::env(CHIP_GD) : 128}]
  set db [ord::get_db]; set blk [ord::get_db_block]
  set clkbt [$blk findBTerm clk]; set clk [$clkbt getNet]
  set u [expr {double([[$db getTech] getDbUnitsPerMicron])}]
  set CKC [expr {[info exists ::env(CKCELL)] ? $::env(CKCELL) : "INVx13_ASAP7_75t_R"}]   ;# inverting stage cell
  set CKB [expr {[info exists ::env(CKBUF)] ? $::env(CKBUF) : "BUFx24_ASAP7_75t_R"}]     ;# non-inverting stage cell
  set ::CKPER [expr {[info exists ::env(CKPER)] ? int($::env(CKPER)) : 8}]
  if {$::CKPER < 1} { puts "CHIPTRUNK_FAIL CKPER=$::CKPER"; return }
  set mB [$db findMaster $CKC]; set mU [$db findMaster $CKB]
  if {$mB eq "NULL" || $mU eq "NULL"} { puts "CHIPTRUNK_FAIL trunk cells $CKC / $CKB not found"; return }
  set ::CKMI $mB; set ::CKMB $mU
  array unset ::CKD; set ::CKD([$clk getName]) -1; set ::CKBAD 0   ;# net name -> depth of the stage driving it (clk port = -1)
  set STEP [expr {int(((([info exists ::env(CKSTEP)]) ? $::env(CKSTEP) : 133)) * $u)}]
  set GX [expr {int($::env(CHIP_GX) * $u)}]
  set XV [expr {int($GX / 2)}]                 ;# vertical line of the core tree
  set XG [expr {$XV + int(20 * $u)}]           ;# vertical line of the glue tree
  set XS [expr {int(24 * $u)}]                 ;# first vertical line of the serpentine (24 ~ 72 um: left of the R / M blocks (core left edge - 224 ~ 136 um))
  set dy [expr {int(0.27 * $u)}]
  proc mk {blk m name x y} { set i [odb::dbInst_create $blk $m $name]; $i setLocation $x $y; $i setPlacementStatus PLACED; return $i }
  proc pin {i name} { foreach it [$i getITerms] { if {[[$it getMTerm] getName] eq $name} { return $it } }; return "" }
  # v6: each stage's cell is chosen by depth (parameter m no longer used, kept so call sites need no change)
  proc ckm {d} { return [expr {($d % $::CKPER) == ($::CKPER - 1) ? $::CKMI : $::CKMB}] }
  proc ckd {net} { set nm [$net getName]; return [expr {[info exists ::CKD($nm)] ? $::CKD($nm) + 1 : -999}] }
  proc stage {blk m name x y src} {
    set d [ckd $src]; if {$d < 0} { incr ::CKBAD }
    set i [mk $blk [ckm [expr {$d < 0 ? 0 : $d}]] $name $x $y]; [pin $i A] connect $src
    set n [odb::dbNet_create $blk "${name}_n"]; $n setSigType CLOCK; [pin $i Y] connect $n; set ::CKD([$n getName]) $d; return $n
  }
  # leaf driver (output net name given: clk_T<k> / clk_G<k> / clk_GM), cell also chosen by depth
  proc leafdrv {blk name x y src lname} {
    set d [ckd $src]; if {$d < 0} { incr ::CKBAD }
    set b [mk $blk [ckm [expr {$d < 0 ? 0 : $d}]] $name $x $y]; [pin $b A] connect $src
    set ln [odb::dbNet_create $blk $lname]; $ln setSigType CLOCK; [pin $b Y] connect $ln; set ::CKD($lname) $d; return $ln
  }
  # one stage every STEP along a straight line (x or y direction)
  proc walk {blk m pfx dir fix a0 a1 src STEP} {
    set n $src; set k 0; set L [expr {abs($a1 - $a0)}]; set d $STEP
    while {$d < $L} {
      set a [expr {$a0 + ($a1 > $a0 ? $d : -$d)}]
      if {$dir eq "x"} { set n [stage $blk $m "${pfx}$k" $a $fix $n] } else { set n [stage $blk $m "${pfx}$k" $fix $a $n] }
      incr k; incr d $STEP
    }
    return [list $n $k]
  }
  # vertical symmetric binary tree (shared by the core tree and the glue tree; pfx distinguishes names). PT: each item {k _ _ _ y}. Returns for each leaf {k leaf-net long-wire-stages fork-stages}
  proc vtree {blk mB pfx PT lo hi xv ys net lev STEP u} {
    if {$lo == $hi} {
      set yk [lindex [lindex $PT $lo] 4]
      lassign [walk $blk $mB "${pfx}_v${lo}_" y $xv $ys $yk $net $STEP] n ns
      return [list [list $lo $n $ns 0]]
    }
    set yc [expr {([lindex [lindex $PT $lo] 4] + [lindex [lindex $PT $hi] 4]) / 2}]
    lassign [walk $blk $mB "${pfx}_b${lev}_${lo}_" y $xv $ys $yc $net $STEP] n ns
    set x2 [expr {$xv + int(2 * $u)}]
    set nb [stage $blk $mB "${pfx}_B${lev}_${lo}" $x2 $yc $n]
    set mid [expr {($lo + $hi) / 2}]
    set L [vtree $blk $mB $pfx $PT $lo $mid $xv $yc $nb [expr {$lev + 1}] $STEP $u]
    set R [vtree $blk $mB $pfx $PT [expr {$mid + 1}] $hi $xv $yc $nb [expr {$lev + 1}] $STEP $u]
    set out {}
    foreach l [concat $L $R] { lassign $l k nn kl kb; lappend out [list $k $nn [expr {$kl + $ns}] [expr {$kb + 1}]] }
    return $out
  }
  # cores (master npu_array), ordered by K[k]; clk pin positions
  set C {}
  foreach i [$blk getInsts] { if {[[$i getMaster] getName] eq "npu_array"} { regexp {K\\?\[(\d+)\\?\]} [$i getName] -> k; lappend C [list $k $i] } }
  set C [lsort -integer -index 0 $C]
  set NC [llength $C]
  if {$NC != 8} { puts "CHIPTRUNK_FAIL $NC core instances (should be 8)"; return }
  set CP {}; set GPT {}
  foreach c $C {
    lassign $c k i; set it [$i findITerm clk]
    if {$it eq "NULL" || $it eq ""} { puts "CHIPTRUNK_FAIL [$i getName] has no clk pin"; return }
    set b [$it getBBox]; set cb [$i getBBox]
    set yk [expr {[$cb yMin] - int(20.25 * $u)}]             ;# core leaf: half a channel below the core's bottom edge
    lappend CP [list $k $i $it [expr {([$b xMin] + [$b xMax]) / 2}] $yk]
    lappend GPT [list $k "" "" 0 [expr {[$cb yMin] + int(340 * $u)}]]   ;# glue leaf: glue center of core k (middle of R_k / s2)
  }
  set ys {}; foreach c $CP { lappend ys [lindex $c 4] }
  set ym [expr {([lindex $ys 0] + [lindex $ys end]) / 2}]
  # port -> root
  set pb [lindex [$clkbt getBPins] 0]; set pbb [lindex [$pb getBoxes] 0]
  set yp [expr {([$pbb yMin] + [$pbb yMax]) / 2}]
  set src [stage $blk $mB ctrunk_p [expr {int(4 * $u)}] $yp $clk]
  lassign [walk $blk $mB "ctrunk_r" y $XV $yp $ym $src $STEP] n nr
  set n0 [stage $blk $mB ctrunk_0 $XV $ym $n]
  # ---- core branch
  set LV [vtree $blk $mB ctrunk $CP 0 [expr {$NC - 1}] $XV $ym $n0 0 $STEP $u]
  set nst {}; set nsh {}
  foreach l $LV {
    lassign $l k n nl nb
    lassign [lindex $CP $k] kk i it px yk
    lassign [walk $blk $mB "ctrunk_h${k}_" x $yk $XV $px $n $STEP] nh nhs
    $it disconnect
    set ln [leafdrv $blk "ctrunk_t$k" $px [expr {$yk + 2 * $dy}] $nh "clk_T$k"]; $it connect $ln
    lappend nst "$nl+$nb"; lappend nsh $nhs
  }
  set nsu [lsort -unique $nst]; set nhu [lsort -unique -integer $nsh]
  set msg [list "cores $NC: port to root $nr stages, vertical tree [join $nsu /] stages ([expr {[llength $nsu] == 1 ? "all 8 equal" : "unequal <<<"}]), horizontal [join $nhu /] stages ([expr {[llength $nhu] == 1 ? "all 8 equal" : "unequal <<<"}]), 1 driver stage"]
  # ---- glue branch: serpentine delay of GD stages (split from the output of root ctrunk_0, sharing port -> root with the core branch)
  #   Path: from (XS, ym) go down LEG, right 12 um, back up to ym, right, down ... one stage every STEP. The number of legs is even (4, or 6 / 8 if not deep enough),
  #   LEG = GD x STEP / legs, so the last stage returns exactly to y = ym and only a short horizontal run is left to the glue tree root (no stage drags a long wire).
  set NLEG 4
  while {$GD * $STEP / $NLEG > $ym - int(150 * $u)} { incr NLEG 2 }
  # v3 (12-12): leg spacing varies with the number of legs; the rightmost vertical line is fixed at XS + 48 um (= 72 um, same as 4 legs x 12 um), so it does not overlap the R / M blocks (x >= about 78 um).
  #   With CHIP_GD 114: 114 x 133 / 4 = 3790 > ym - 150 (3381) -> 6 legs x 8 um; the old 12 um would reach 96 um.
  set LEG [expr {$GD * $STEP / $NLEG}]; set LANE [expr {int(min(12.0, 48.0 / $NLEG) * $u)}]
  set n $n0
  for {set j 0} {$j < $GD} {incr j} {
    set s [expr {($j + 1) * $STEP}]; set leg [expr {$s / $LEG}]; set off [expr {$s % $LEG}]
    set x [expr {$XS + $leg * $LANE}]
    set y [expr {($leg % 2) == 0 ? $ym - $off : $ym - $LEG + $off}]
    set n [stage $blk $mB "gtrunk_s$j" $x $y $n]
  }
  # serpentine end (XS + NLEG x LANE, ym) -> along the vertical line to the midpoint yg of the glue leaves (core leaves are in the channels, glue leaves next to the cores; the midpoint is about 360 um above ym)
  #   -> glue tree root gtrunk_0 (XG, yg). These few stages are shared by all glue and just act as a few more GD stages.
  set yg [expr {([lindex [lindex $GPT 0] 4] + [lindex [lindex $GPT end] 4]) / 2}]
  lassign [walk $blk $mB "gtrunk_w" y [expr {$XS + $NLEG * $LANE}] $ym $yg $n $STEP] n nw
  set g0 [stage $blk $mB gtrunk_0 $XG $yg $n]
  set GV [vtree $blk $mB gtrunk $GPT 0 [expr {$NC - 1}] $XG $yg $g0 0 $STEP $u]
  set gst {}; set GL {}; set GB {}
  foreach l $GV {
    lassign $l k n nl nb
    set yk [lindex [lindex $GPT $k] 4]
    leafdrv $blk "gtrunk_L$k" $XG [expr {$yk + 2 * $dy}] $n "clk_G$k"
    lappend gst "$nl+$nb"; lappend GL $nl; lappend GB $nb
  }
  set gsu [lsort -unique $gst]
  if {[llength $gsu] != 1} { puts "CHIPTRUNK_FAIL glue tree leaves have different stage counts: $gst"; return }
  set NLONG [lindex $GL 0]; set NBR [lindex $GB 0]
  # center branch: starts from the glue tree root g0, NLONG long-wire stages (STEP each, folding between y = ym and ym + STEP, x moving right 2 um per stage) + NBR short stages -> gtrunk_LM
  set n $g0; set xm [expr {$XG + int(30 * $u)}]
  for {set j 0} {$j < $NLONG} {incr j} {
    set n [stage $blk $mB "gtrunk_m$j" [expr {$xm + $j * int(2 * $u)}] [expr {($j % 2) == 0 ? $yg + $STEP : $yg}] $n]
  }
  set xe [expr {$xm + $NLONG * int(2 * $u)}]; set ye [expr {($NLONG % 2) == 0 ? $yg : $yg + $STEP}]
  for {set j 0} {$j < $NBR} {incr j} { set n [stage $blk $mB "gtrunk_mb$j" [expr {$xe + ($j + 1) * int(2 * $u)}] $ye $n] }
  set lnm [leafdrv $blk gtrunk_LM [expr {$xe + ($NBR + 1) * int(2 * $u)}] [expr {$ye + 2 * $dy}] $n "clk_GM"]
  lappend msg "glue: serpentine delay $GD stages ($NLEG legs, [format %.0f [expr {$LEG / $u}]] um each, leg spacing [format %.0f [expr {$LANE / $u}]] um, rightmost [format %.0f [expr {($XS + $NLEG * $LANE) / $u}]] um) + $nw stages to the glue tree root + glue tree [join $gsu] stages (all 8 equal) + center branch $NLONG+$NBR stages (same as the leaves), 1 driver stage"
  # ---- grouping of glue register clock pins: those on clk other than cores / trunk
  array set G {}
  foreach it [$clk getITerms] {
    set i [$it getInst]; set nm [$i getName]
    if {[string match "ctrunk_*" $nm] || [string match "gtrunk_*" $nm]} continue
    if {[regexp {K\\?\[(\d+)\\?\]\.} $nm -> k]} { lappend G(G$k) $it } else { lappend G(GM) $it }
  }
  set nglue 0; set gm {}
  foreach grp {G0 G1 G2 G3 G4 G5 G6 G7 GM} {
    if {![info exists G($grp)] || [llength $G($grp)] == 0} { puts "CHIPTRUNK_FAIL glue group $grp has no clock pins"; return }
    set ln [$blk findNet "clk_$grp"]
    foreach it $G($grp) { $it disconnect; $it connect $ln }
    incr nglue [llength $G($grp)]; lappend gm "$grp [llength $G($grp)]"
  }
  lappend msg "glue clock pins $nglue ([join $gm {, }])"
  # ---- v4 polarity: walk back from every leaf net to the clk port and count inverters (master INV*)
  proc ninv {blk clk net} {
    set c 0; set n $net
    for {set g 0} {$g < 5000} {incr g} {
      if {$n eq $clk} { return $c }
      set d ""; foreach it [$n getITerms] { if {[$it isOutputSignal]} { set d $it; break } }
      if {$d eq ""} { return -1 }
      set i [$d getInst]; if {[string match "INV*" [[$i getMaster] getName]]} { incr c }
      set a [pin $i A]; if {$a eq "" || [$a getNet] eq "NULL"} { return -1 }
      set n [$a getNet]
    }
    return -1
  }
  proc insb {blk m i nm} {   ;# insert one stage before input A of cell i (v6: call sites pass the inverter INVx13, shifted left 3 um)
    set a [pin $i A]; set n [$a getNet]; lassign [$i getLocation] x y
    set j [mk $blk $m $nm [expr {$x - int(3 * [[[ord::get_db] getTech] getDbUnitsPerMicron])}] $y]
    $a disconnect; [pin $j A] connect $n
    set nn [odb::dbNet_create $blk "${nm}_n"]; $nn setSigType CLOCK; [pin $j Y] connect $nn; $a connect $nn
  }
  if {$::CKBAD > 0} { puts "CHIPTRUNK_FAIL $::CKBAD stages could not find the depth of their previous stage (cell type undetermined)"; return }
  set pol {}
  foreach rnd {0 1} {
    set pc {}; set pg {}
    for {set k 0} {$k < $NC} {incr k} { lappend pc [ninv $blk $clk [$blk findNet "clk_T$k"]]; lappend pg [ninv $blk $clk [$blk findNet "clk_G$k"]] }
    lappend pg [ninv $blk $clk [$blk findNet "clk_GM"]]
    set pol "cores [join $pc /] glue [join $pg /]"
    if {[lsearch $pc -1] >= 0 || [lsearch $pg -1] >= 0} { puts "CHIPTRUNK_FAIL counting inverters back was broken: $pol"; return }
    set fixc [expr {[lindex $pc 0] % 2}]; set fixg [expr {[lindex $pg 0] % 2}]
    if {[llength [lsort -unique $pc]] != 1 || [llength [lsort -unique $pg]] != 1} { puts "CHIPTRUNK_FAIL branches have different inversion counts: $pol"; return }
    if {!$fixc && !$fixg} break
    if {$rnd == 1} { puts "CHIPTRUNK_FAIL polarity still wrong after inserting a stage: $pol"; return }
    if {$fixc} { for {set k 0} {$k < $NC} {incr k} { insb $blk $mB [$blk findInst "ctrunk_t$k"] "ctrunk_x$k" } ; lappend msg "core branches odd -> 1 stage inserted before each ctrunk_t" }
    if {$fixg} { insb $blk $mB [$blk findInst gtrunk_0] gtrunk_x ; lappend msg "glue odd -> 1 stage inserted before gtrunk_0" }
  }
  set nbu 0; set nin 0
  foreach i [$blk getInsts] { set nm [$i getName]; if {[string match "ctrunk*" $nm] || [string match "gtrunk*" $nm]} { if {[[$i getMaster] getName] eq $CKC} { incr nin } else { incr nbu } } }
  lappend msg "trunk cells $CKB + one $CKC every $::CKPER stages (by depth; non-inverting $nbu, inverting $nin); polarity (inversion counts, should all be even) $pol"
  puts "CHIPTRUNK_POL OK $pol"
  # trunk not dont_touch (16-tile pair4: RSZ-3006). Glue leaf drivers legalized first, then FIRM (against TritonCTS clock-gate cloning).
  set nck 0; foreach i [$blk getInsts] { if {[string match "ctrunk*" [$i getName]] || [string match "gtrunk*" [$i getName]]} { incr nck } }
  if {[info exists ::env(CELL_PAD_IN_SITES_DETAIL_PLACEMENT)]} {
    catch {set_placement_padding -global -left $::env(CELL_PAD_IN_SITES_DETAIL_PLACEMENT) -right $::env(CELL_PAD_IN_SITES_DETAIL_PLACEMENT)}
  }
  set dpm "detailed_placement_helper"
  if {[info exists ::env(CHIPTRUNK_NODPL)] && $::env(CHIPTRUNK_NODPL) == 1} { set dpm "skipped (smoke)" } elseif {[catch {detailed_placement_helper -quiet} e1]} { set dpm "detailed_placement ($e1)"; if {[catch {detailed_placement} e2]} { set dpm "legalization failed ($e2) <<<" } }
  set nfx 0
  foreach grp {0 1 2 3 4 5 6 7 M} { set i [$blk findInst "gtrunk_L$grp"]; if {$i ne "NULL"} { $i setPlacementStatus FIRM; incr nfx } }
  lappend msg "trunk buffers $nck (not dont_touch); legalization: $dpm; fixed (FIRM) $nfx buffers"
  # industry practice: double the spacing of clock trunk wires (NDR); subtrees built by CTS itself use -apply_ndr half (CTS_ARGS).
  # the create_ndr form was tried in the container (12-10 ndrtest t3, form Q: read back M4/M5 spacing 0.048, M6/M7 0.064)
  set ndrmsg ""
  if {[catch {
    if {[$blk findNonDefaultRule CLK2S] eq "NULL"} { create_ndr -name CLK2S -spacing {M4 0.048 M5 0.048 M6 0.064 M7 0.064} }
    set r [$blk findNonDefaultRule CLK2S]
    set s4 [[$r getLayerRule [[$db getTech] findLayer M4]] getSpacing]; set s7 [[$r getLayerRule [[$db getTech] findLayer M7]] getSpacing]
    set nn 0
    foreach n [$blk getNets] {
      set nm [$n getName]
      if {$n eq $clk || ([$n getSigType] eq "CLOCK" && ([string match "*_n" $nm] || [string match "clk_T*" $nm]))} { assign_ndr -ndr CLK2S -net $nm; incr nn }
    }
    if {$s4 != int(0.048 * $u) || $s7 != int(0.064 * $u) || $nn < 20} { set ndrmsg "NDR CLK2S wrong (M4 spacing $s4, M7 $s7, on $nn wires) <<<" } else { set ndrmsg "NDR CLK2S (2x spacing) on $nn trunk wires" }
  } e]} { set ndrmsg "NDR failed: $e <<<" }
  lappend msg $ndrmsg
  if {[catch {set_max_transition 100 -clock_path [all_clocks]} e]} { lappend msg "clock transition constraint not set: $e <<<" } else { lappend msg "clock transition limit 100 ps" }
  # v5 (12-12 late): ORFS cts.tcl line 10 calls repair_clock_inverters after this hook and before clock_tree_synthesis.
  #   OpenROAD source (Resizer: findClkInverters / cloneClkInverter): it handles *every* inverter in the clock network regardless of fanout, skipping only dont_touch instances;
  #   it clones one inverter per load at the load's position and deletes the original and its output net -> the hand-built INVx13 trunk gets dismantled / moved / rewired stage by stage (the NDR on the old nets is lost with them),
  #   the 9 leaf drivers each get cloned into thousands, the clk_G* nets are deleted -> 37063218 CTS-0056. The trunk cannot be dont_touch either (RSZ-3006: CTS -repair_clock_nets must insert buffers on trunk wires).
  #   This design has no inverters on the clock network other than this trunk (checked in gate 1), so this step only does damage for us -> replaced by a no-op in this openroad session (prints CHIPTRUNK_RCI when called).
  set rcimsg "failed to replace repair_clock_inverters with a no-op <<<"
  if {[info commands ::orfs_rci_orig] ne ""} {
    set rcimsg "repair_clock_inverters replaced by a no-op (already replaced earlier)"
  } elseif {[info commands ::repair_clock_inverters] ne ""} {
    if {[catch {
      rename ::repair_clock_inverters ::orfs_rci_orig
      proc ::repair_clock_inverters {args} { puts "CHIPTRUNK_RCI repair_clock_inverters skipped (hand-built inverter trunk, cloning not allowed)" }
    } e]} { set rcimsg "failed to replace repair_clock_inverters with a no-op: $e <<<" } else { set rcimsg "repair_clock_inverters replaced by a no-op" }
  } else {
    set rcimsg "repair_clock_inverters command does not exist <<<"
  }
  lappend msg $rcimsg
  puts "CHIPTRUNK root ([format %.1f [expr {$XV / $u}]], [format %.1f [expr {$ym / $u}]]) um, [expr {$STEP / $u}] um per stage; [join $msg {; }]"
}
chiptrunk_run
