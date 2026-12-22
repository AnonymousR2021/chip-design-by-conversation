# read-only: wire delay / cell delay / fanout of the worst u_dq -> u_dl path, positions of the two registers, how many u_dl in each of the four channels
source $::env(PLATFORM_DIR)/setRC.tcl
set_wire_rc -clock -layer M8
estimate_parasitics -placement
set_propagated_clock [get_clocks clk]
set blk [ord::get_db_block]; set u [expr double([[[ord::get_db] getTech] getDbUnitsPerMicron])]
set m [[$blk findInst u] getBBox]; array set C {L 0 R 0 T 0 B 0}
foreach i [$blk getInsts] {
  if {![regexp {^u_dl/} [$i getName]] || ![regexp {DFF} [[$i getMaster] getName]]} continue
  set b [$i getBBox]; set x [expr ([$b xMin]+[$b xMax])/2]; set y [expr ([$b yMin]+[$b yMax])/2]
  if {$x < [$m xMin]} { incr C(L) } elseif {$x > [$m xMax]} { incr C(R) } elseif {$y > [$m yMax]} { incr C(T) } else { incr C(B) }
}
puts "UDL left $C(L) right $C(R) top $C(T) bottom $C(B)"
set ps [find_timing_paths -path_delay max -corner wc -from [get_clocks clk] -to [get_clocks clk] -group_path_count 1 -endpoint_path_count 1]
foreach p $ps {
  set s [get_full_name [get_property $p startpoint]]; set e [get_full_name [get_property $p endpoint]]
  foreach n [list $s $e] {
    regsub {/[^/]+$} $n {} inst; set i [$blk findInst $inst]
    if {$i ne "NULL" && $i ne ""} { set b [$i getBBox]; puts "LOC $inst [format %.1f [expr [$b xMin]/$u]] [format %.1f [expr [$b yMin]/$u]]" } else { puts "LOC $inst (not found by name)" }
  }
}
puts "==PATH=="
report_checks -path_delay max -corner wc -from [get_clocks clk] -to [get_clocks clk] -fields {cap slew fanout} -digits 1
puts "==END=="
