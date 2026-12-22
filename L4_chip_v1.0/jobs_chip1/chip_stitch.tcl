# chip: after the power grid is built (POST PDN hook), connect the top-level vertical M9 stripes to the M9 power pins of the 8 cores. Same as the 16-tile pdn_stitch.tcl (which connects tiles), with two changes:
#   (1) the macro is npu_array (core), not npu_tile.
#   (2) each M9 power stripe of a core is several RECTs in the LEF (1,398 each for VDD / VSS, 354 x positions); only the piece touching the core's top / bottom edge needs connecting;
#       middle pieces are not checked (the 16-tile version checks both ends of every piece, which on a core would count all middle pieces as "not found").
#   12-09 (chip1d 36475455): each M9 stripe in the core LEF is 3 RECTs (whole 0 ~ 961.74 + bottom end 0 ~ 0.04 + top end 961.70 ~ 961.74),
#     so 2 pieces touch each of the bottom / top edges -> the first time each end was patched twice (22,656 = expected 11,328 x 2). Now deduplicated by (core, net, x, top / bottom), each end handled once.
#   Cores are stacked vertically with channels between them: pdngen cuts the top-level M9 stripes at the core outline; here, for every M9 pin piece touching a core edge, find the nearest top-level M9 stripe segment at the same x
#   and fill the gap with a same-net M9 piece (only up to the core boundary, never into the core). Prints the summary "STITCHSUM ...".
proc chip_stitch {} {
  set blk [ord::get_db_block]; set u [expr {double([[[ord::get_db] getTech] getDbUnitsPerMicron])}]
  set m9 [[[ord::get_db] getTech] findLayer M9]
  set cores {}; foreach i [$blk getInsts] { if {[[$i getMaster] getName] eq "npu_array"} { lappend cores $i } }
  array set CNT {ok 0 patched 0 miss 0 misalign 0 ends 0}; array set SEEN {}
  foreach n {VDD VSS} {
    set net [$blk findNet $n]
    set segs {}
    foreach sw [$net getSWires] { foreach w [$sw getWires] { if {![$w isVia] && [$w getTechLayer] eq $m9} { lappend segs [list [$w xMin] [$w xMax] [$w yMin] [$w yMax]] } } }
    set sw [lindex [$net getSWires] 0]
    foreach t $cores {
      set tb [$t getBBox]; lassign [$t getLocation] lx ly
      set mh [[$t getMaster] getHeight]
      foreach mp [[[$t getMaster] findMTerm $n] getMPins] { foreach g [$mp getGeometry] {
        if {[$g getTechLayer] ne $m9} continue
        set x0 [expr {$lx + [$g xMin]}]; set x1 [expr {$lx + [$g xMax]}]
        foreach side {bottom top} {
          # only pieces touching a core edge: bottom = piece yMin on the core's bottom edge, top = piece yMax on the core's top edge
          if {$side eq "bottom" && [$g yMin] != 0} continue
          if {$side eq "top" && [$g yMax] != $mh} continue
          set key "[$t getName]/$n/$x0/$x1/$side"; if {[info exists SEEN($key)]} continue; set SEEN($key) 1
          incr CNT(ends)
          set ye [expr {$side eq "bottom" ? [$tb yMin] : [$tb yMax]}]
          set best ""; set bd 1e18
          foreach s $segs { lassign $s a b c d
            if {$b <= $x0 || $a >= $x1} continue
            if {abs($a - $x0) > 1 || abs($b - $x1) > 1} { incr CNT(misalign); continue }
            set dd [expr {$side eq "bottom" ? $ye - $d : $c - $ye}]
            if {$dd >= 0 && $dd < $bd} { set bd $dd; set best $s }
          }
          if {$best eq ""} { incr CNT(miss); continue }
          if {$bd == 0} { incr CNT(ok); continue }
          if {$bd > 60 * $u} { incr CNT(miss); continue }
          lassign $best a b c d
          if {$side eq "bottom"} { odb::dbSBox_create $sw $m9 $x0 $d $x1 $ye STRIPE } else { odb::dbSBox_create $sw $m9 $x0 $ye $x1 $c STRIPE }
          incr CNT(patched)
        }
      } }
    }
  }
  puts "STITCHSUM cores [llength $cores], power pin ends touching core edges $CNT(ends): already connected $CNT(ok), patched $CNT(patched), not found $CNT(miss), misaligned stripe segments $CNT(misalign)"
}
chip_stitch
