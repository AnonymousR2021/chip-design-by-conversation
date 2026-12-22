read_db [lindex [lsort [glob /gds/orfs/results/asap7/npu_tile/base/3_*place*.odb]] end]
set f [open /gds/pins_placed.txt w]
foreach t [[ord::get_db_block] getBTerms] {
  set p [lindex [$t getBPins] 0]; if {$p eq ""} continue
  set bb [$p getBBox]; puts $f "[$t getName] [expr ([$bb xMin] + [$bb xMax]) / 2] [expr ([$bb yMin] + [$bb yMax]) / 2]"
}
close $f
