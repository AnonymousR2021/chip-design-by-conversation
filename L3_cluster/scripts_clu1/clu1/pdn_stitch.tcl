# 2-tile: after the power grid is built (POST PDN hook), connect the top-level vertical M9 stripes to the M9 power pins of the two tiles.
#   Top-level M9 stripes and the tile M9 pins are at the same x (offset computed from the tile pins by pdn_pair.tcl); pdngen cuts the top-level stripes at the tile outline (OBS).
#   Here, for each M9 pin of each tile, find the nearest top-level M9 stripe segment at the same x at both the top and bottom ends, and fill the gap with a same-net M9 piece (only up to the tile boundary, never into the tile).
#   Prints "STITCH <net> <tile> <bottom/top> <patched / already connected / not found>" and the summary "STITCHSUM ...".
proc pair_stitch {} {
  set blk [ord::get_db_block]; set u [expr {double([[[ord::get_db] getTech] getDbUnitsPerMicron])}]
  set m9 [[[ord::get_db] getTech] findLayer M9]
  set tiles {}; foreach i [$blk getInsts] { if {[[$i getMaster] getName] eq "npu_tile"} { lappend tiles $i } }
  array set CNT {ok 0 patched 0 miss 0 misalign 0}
  foreach n {VDD VSS} {
    set net [$blk findNet $n]
    # existing top-level M9 stripe segments (not vias)
    set segs {}
    foreach sw [$net getSWires] { foreach w [$sw getWires] { if {![$w isVia] && [$w getTechLayer] eq $m9} { lappend segs [list [$w xMin] [$w xMax] [$w yMin] [$w yMax]] } } }
    set sw [lindex [$net getSWires] 0]
    foreach t $tiles {
      set tb [$t getBBox]; lassign [$t getLocation] lx ly
      set mt [[$t getMaster] findMTerm $n]
      foreach mp [$mt getMPins] { foreach g [$mp getGeometry] {
        if {[$g getTechLayer] ne $m9} continue
        set x0 [expr {$lx + [$g xMin]}]; set x1 [expr {$lx + [$g xMax]}]
        foreach side {bottom top} {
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
          if {$bd > 40 * $u} { incr CNT(miss); continue }
          lassign $best a b c d
          if {$side eq "bottom"} { odb::dbSBox_create $sw $m9 $x0 $d $x1 $ye STRIPE } else { odb::dbSBox_create $sw $m9 $x0 $ye $x1 $c STRIPE }
          incr CNT(patched)
        }
      } }
    }
  }
  puts "STITCHSUM already connected $CNT(ok), patched $CNT(patched), not found $CNT(miss), misaligned stripe segments $CNT(misalign)"
}
pair_stitch
