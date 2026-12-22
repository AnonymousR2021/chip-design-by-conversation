read_db [lindex [lsort [glob /gds/orfs/results/asap7/npu_chip/base/2_*floorplan*.odb]] end]
set blk [ord::get_db_block]; set u [expr {double([[[ord::get_db] getTech] getDbUnitsPerMicron])}]
foreach n {VDD VSS} {
  set net [$blk findNet $n]; set L {}; set V 0
  foreach sw [$net getSWires] { foreach w [$sw getWires] { if {[$w isVia]} { incr V; continue }; lappend L [[$w getTechLayer] getName] } }
  set c {}; foreach l [lsort -unique $L] { lappend c "$l x[llength [lsearch -all $L $l]]" }
  puts "PDN $n power stripes: [join $c {, }]  vias $V"
  set r [catch {check_power_grid -net $n -floorplanning -error_file /gds/pgerr_fp_$n.rpt} e]
  if {$r && [regexp -nocase {floorplanning|error_file|unknown|invalid|usage} $e]} { puts "PGCHECK_NOTE $n options not accepted ($e), falling back to no options"; set r [catch {check_power_grid -net $n} e] }
  if {$r} { puts "PGCHECK_FAIL $n $e" } else { puts "PGCHECK_OK $n" }
}
foreach i [$blk getInsts] { if {[[$i getMaster] getName] eq "npu_array"} { set b [$i getBBox]; puts "COREPOS [$i getName] [expr {[$b xMin] / $u}] [expr {[$b yMin] / $u}] [$i getPlacementStatus] [$i getOrient]" } }
# standard-cell rows / sites (the detailed-placement grid is built from these; the 16-tile 3_5 used 49.5 GB)
set nr 0; set ns 0; foreach r [$blk getRows] { incr nr; incr ns [$r getSiteCount] }
puts "ROWS $nr rows, sites $ns ([format %.2f [expr {$ns * 0.054 * 0.27 / 1e6}]] mm^2)"
# chip I/O pins: layer / whether all on the left edge
# (36528482: after floorplan the pins have no shapes yet -- ORFS places them per IO_CONSTRAINTS only at 3_2 place_pins; so only counted here, the real check is in placechk after placement)
set nl 0; set no 0; set nu 0
set d [$blk getDieArea]
foreach t [$blk getBTerms] { if {[$t getSigType] eq "POWER" || [$t getSigType] eq "GROUND"} continue
  set bp [lindex [$t getBPins] 0]; if {$bp eq "" || [llength [$bp getBoxes]] == 0} { incr nu; continue }; set b [lindex [$bp getBoxes] 0]
  if {[$b xMin] <= [$d xMin] + 1000} { incr nl } else { incr no } }
puts "IOCHK left $nl, not left $no, not placed yet $nu"
