# s2pre.tcl -- before ORFS 3_3 global placement (PRE_GLOBAL_PLACE_TCL). v2 (12-10, npu_chip v2 repeater chains).
# Background (36694643): the glue is very sparse, GPL congestion is low enough from the start so it stops after 50 seconds, and the stage-2 glue all crowds at the center. The v1 hook pinned K[k].u_s2 next to core k (36725220 passed).
# v2 pins every core's glue modules by name (FIRM); global placement places the remaining cells around them; s2post.tcl sets them back to PLACED after global placement.
#   u_s2  : cells driving core k's input pins -> that pin's y; the rest follow the same-group cell they drive; x = core left edge - 5 ~ 57 um (staggered 2.2 um every 24)
#   u_loc : cells driven by core k's output pins -> that pin's y; the rest follow the same-group cell driving them; x = core left edge - 65 ~ 117 um
#   u_r / u_cr (R_k): y = bottom edge of core k + RY (340 um, same y as the glue leaves in chiptrunk.tcl), repeater word arranged bit by bit in a block, x = core left edge - 135 ~ 225 um
#   u_m / u_cm (M_k): y = midpoint of R_k and the R toward the center; x as above
#   center (12-11, added after 36877889): top-level flip-flops (s1_* / o_rdata / busy / done / cst / cgcnt, no K[ in the name) arranged in a block,
#     y = midpoint of the two R nearest the center (between R_{H-1} and R_H, same y as the glue tree root / center branch in chiptrunk.tcl), x as for R.
#     The first v2 round (36872424) did not pin them: s1 followed the 1145 host pins scattered over y 3217 ~ 4612, s1 -> R4 farthest over 1.2 mm, SS setup -232 ps,
#     and 36877889 after timing repair reached exactly 0.0 (no margin). Pinned at the midpoint, it is about 0.5 mm each to R_{H-1} / R_H. pin -> s1 / o_rdata -> pin are I/O false paths.
# Prints "S2PRE core k group: n, y a ~ b" and "S2PRE_DONE" (for the gates).
set blk [ord::get_db_block]
set u [[[ord::get_db] getTech] getDbUnitsPerMicron]
set RY [expr {int(340 * $u)}]
array set CORE {}
foreach i [$blk getInsts] {
  if {[[$i getMaster] getName] eq "npu_array"} { if {[regexp {K\\?\[(\d+)\\?\]} [$i getName] -> k]} { set CORE($k) $i } }
}
set NC [array size CORE]
if {$NC != 8} { puts "S2PRE_FAIL $NC cores, should be 8"; error "S2PRE: core count" }
set H [expr {$NC / 2}]
# grouping: G(k,grp) = instance list
array set G {}
foreach i [$blk getInsts] {
  if {[[$i getMaster] getType] ne "CORE"} continue
  if {[regexp {K\\?\[(\d+)\\?\]\.(?:[A-Z]+\.)*(u_s2|u_loc|u_r|u_cr|u_m|u_cm)/} [$i getName] -> k g]} { lappend G($k,$g) $i }
}
# R y per core
array set YR {}
foreach k [lsort -integer [array names CORE]] { set YR($k) [expr {[[$CORE($k) getBBox] yMin] + $RY}] }
# located by pin: dir out = cell drives a core pin (u_s2), in = cell driven by a core pin (u_loc)
proc pin_targets {cells cid dir} {
  upvar T T
  set nd 0
  foreach i $cells {
    set ys {}
    foreach it [$i getITerms] {
      if {$dir eq "out" && ![$it isOutputSignal]} continue
      if {$dir eq "in" && ![$it isInputSignal]} continue
      set n [$it getNet]; if {$n eq "NULL" || $n eq ""} continue
      foreach t2 [$n getITerms] {
        if {[[$t2 getInst] getId] == $cid} { set bb [$t2 getBBox]; lappend ys [expr {([$bb yMin] + [$bb yMax]) / 2}] }
      }
    }
    if {[llength $ys]} { set ys [lsort -integer $ys]; set T([$i getId]) [lindex $ys [expr {[llength $ys] / 2}]]; incr nd }
  }
  # the rest: out direction follows the located cell it drives, in direction follows the located cell driving it (3 passes)
  for {set pass 0} {$pass < 3} {incr pass} {
    foreach i $cells {
      set id [$i getId]; if {[info exists T($id)]} continue
      set ys {}
      foreach it [$i getITerms] {
        if {$dir eq "out" && ![$it isOutputSignal]} continue
        if {$dir eq "in" && ![$it isInputSignal]} continue
        set n [$it getNet]; if {$n eq "NULL" || $n eq ""} continue
        foreach t2 [$n getITerms] { set j [[$t2 getInst] getId]; if {$j != $id && [info exists T($j)]} { lappend ys $T($j) } }
      }
      if {[llength $ys]} { set ys [lsort -integer $ys]; set T($id) [lindex $ys [expr {[llength $ys] / 2}]] }
    }
  }
  return $nd
}
# place: sorted by target y, x from x1 leftward staggered 2.2 um every NX; y clamped to [ylo, yhi]; set FIRM
proc put {cells ylo yhi x1 NX fallback} {
  upvar T T; upvar u u
  set L {}; set nfb 0
  foreach i $cells { set id [$i getId]; if {[info exists T($id)]} { set y $T($id) } else { set y $fallback; incr nfb }; lappend L [list $y $i] }
  set idx 0; set mn ""; set mx ""
  foreach e [lsort -integer -index 0 $L] {
    lassign $e y i
    set y [expr {max($ylo, min($yhi, $y))}]
    set x [expr {$x1 - int(($idx % $NX) * 2.2 * $u) - [[$i getMaster] getWidth]}]
    $i setLocation $x $y; $i setPlacementStatus FIRM
    if {$mn eq "" || $y < $mn} { set mn $y }; if {$mx eq "" || $y > $mx} { set mx $y }
    incr idx
  }
  return [list $idx $nfb $mn $mx]
}
# block: centered at (xc, yc), NX per row (spacing 2.2 um), row spacing 1.08 um (4 row heights)
proc block {cells xc yc NX} {
  upvar u u
  set n [llength $cells]; set nr [expr {($n + $NX - 1) / $NX}]
  set y0 [expr {$yc - int($nr * 1.08 * $u / 2)}]; set x0 [expr {$xc - int($NX * 2.2 * $u / 2)}]
  set idx 0
  foreach i [lsort -command {apply {{a b} {string compare [$a getName] [$b getName]}}} $cells] {
    $i setLocation [expr {$x0 + int(($idx % $NX) * 2.2 * $u)}] [expr {$y0 + int(($idx / $NX) * 1.08 * $u)}]; $i setPlacementStatus FIRM
    incr idx
  }
  return [list $n [expr {double($y0) / $u}] [expr {double($y0 + int($nr * 1.08 * $u)) / $u}]]
}
set tot 0
foreach k [lsort -integer [array names CORE]] {
  set c $CORE($k); set cid [$c getId]; set cb [$c getBBox]
  set ylo [expr {[$cb yMin] + $u}]; set yhi [expr {[$cb yMax] - $u}]; set gx [$cb xMin]
  foreach g {u_s2 u_loc u_r u_cr} { if {![info exists G($k,$g)]} { puts "S2PRE_FAIL core $k has no $g cells"; error "S2PRE: no $g for $k" } }
  # u_s2
  array unset T
  set nd [pin_targets $G($k,u_s2) $cid out]
  lassign [put $G($k,u_s2) $ylo $yhi [expr {$gx - int(5 * $u)}] 24 $YR($k)] n nfb mn mx
  puts [format "S2PRE core %d u_s2: %d (directly driving core pins %d, using R's y %d), y %.1f ~ %.1f um (core %.1f ~ %.1f)" $k $n $nd $nfb [expr {double($mn) / $u}] [expr {double($mx) / $u}] [expr {double([$cb yMin]) / $u}] [expr {double([$cb yMax]) / $u}]]
  incr tot $n
  # u_loc
  array unset T
  set nd [pin_targets $G($k,u_loc) $cid in]
  lassign [put $G($k,u_loc) $ylo $yhi [expr {$gx - int(65 * $u)}] 24 $YR($k)] n nfb mn mx
  puts [format "S2PRE core %d u_loc: %d (directly on core output pins %d, using R's y %d), y %.1f ~ %.1f um" $k $n $nd $nfb [expr {double($mn) / $u}] [expr {double($mx) / $u}]]
  incr tot $n
  # R_k: u_r + u_cr in one block
  lassign [block [concat $G($k,u_r) $G($k,u_cr)] [expr {$gx - int(180 * $u)}] $YR($k) 40] n a b
  puts [format "S2PRE core %d R (u_r + u_cr): %d, y %.1f ~ %.1f um (target %.1f)" $k $n $a $b [expr {double($YR($k)) / $u}]]
  incr tot $n
  # M_k (only for cores not on either side of the center)
  if {[info exists G($k,u_m)]} {
    set kn [expr {$k < $H ? $k + 1 : $k - 1}]
    set ym [expr {($YR($k) + $YR($kn)) / 2}]
    set cm {}; if {[info exists G($k,u_cm)]} { set cm $G($k,u_cm) }
    lassign [block [concat $G($k,u_m) $cm] [expr {$gx - int(180 * $u)}] $ym 40] n a b
    puts [format "S2PRE core %d M (u_m + u_cm): %d, y %.1f ~ %.1f um (target %.1f, midpoint of the R of cores %d and %d)" $k $n $a $b [expr {double($ym) / $u}] $k $kn]
    incr tot $n
  } elseif {$k != $H - 1 && $k != $H} { puts "S2PRE_FAIL core $k should have u_m"; error "S2PRE: no u_m for $k" }
}
# center block
set MID {}
foreach i [$blk getInsts] {
  set m [$i getMaster]; if {[$m getType] ne "CORE"} continue
  if {![string match "*DFF*" [$m getName]]} continue
  if {[regexp {K\\?\[} [$i getName]]} continue
  lappend MID $i
}
set k0 [expr {$H - 1}]
set ymid [expr {($YR($k0) + $YR($H)) / 2}]
if {[llength $MID] < 100} { puts "S2PRE_FAIL only [llength $MID] center flip-flops"; error "S2PRE: MID" }
lassign [block $MID [expr {[[$CORE($k0) getBBox] xMin] - int(180 * $u)}] $ymid 40] n a b
puts [format "S2PRE center MID: %d flip-flops, y %.1f ~ %.1f um (target %.1f, midpoint of the R of cores %d and %d)" $n $a $b [expr {double($ymid) / $u}] $k0 $H]
incr tot $n
puts "S2PRE_DONE $tot cells fixed in total"
