read_db [lindex [lsort [glob /gds/orfs/results/asap7/npu_tile/base/2_*floorplan*.odb]] end]
set blk [ord::get_db_block]
foreach n {VDD VSS} {
  set net [$blk findNet $n]; set L {}; set V 0
  foreach sw [$net getSWires] { foreach w [$sw getWires] { if {[$w isVia]} { incr V; continue }; lappend L [[$w getTechLayer] getName] } }
  set c {}; foreach l [lsort -unique $L] { lappend c "$l x[llength [lsearch -all $L $l]]" }
  puts "PDN $n power stripes: [join $c {, }]  vias $V"
  if {[catch {check_power_grid -net $n} e]} { puts "PGCHECK_FAIL $n $e" } else { puts "PGCHECK_OK $n" }
}
# number of M7-M8 vias over the hard block (inside the macro outline) = the hard-block power pins are really connected. Classified by the via's lower/upper layer (not by via name), counted separately inside / outside the macro
set u [$blk findInst u]; set bb [$u getBBox]; set nv 0; array set CNT {}
foreach n {VDD VSS} {
  foreach sw [[$blk findNet $n] getSWires] { foreach w [$sw getWires] {
    if {![$w isVia]} continue
    set bl "?"; set tl "?"
    catch { set v [$w getBlockVia]; if {$v ne "NULL" && $v ne ""} { set bl [[$v getBottomLayer] getName]; set tl [[$v getTopLayer] getName] } }
    if {$bl eq "?"} { catch { set v [$w getTechVia]; if {$v ne "NULL" && $v ne ""} { set bl [[$v getBottomLayer] getName]; set tl [[$v getTopLayer] getName] } } }
    set cx [expr {([$w xMin] + [$w xMax]) / 2}]; set cy [expr {([$w yMin] + [$w yMax]) / 2}]
    set in [expr {$cx > [$bb xMin] && $cx < [$bb xMax] && $cy > [$bb yMin] && $cy < [$bb yMax]}]
    set k "$bl-$tl [expr {$in ? {in_macro} : {out_macro}}]"
    if {[info exists CNT($k)]} { incr CNT($k) } else { set CNT($k) 1 }
    if {$in && $bl eq "M7" && $tl eq "M8"} { incr nv }
  } }
}
foreach k [lsort [array names CNT]] { puts "VIAS $k $CNT($k)" }
puts "MACROVIA $nv"
