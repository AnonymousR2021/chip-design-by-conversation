# 2-tile: before detailed routing (PRE_DETAIL_ROUTE_TCL), connect the power pins of cells created after floorplan (clock tree / repair / hold buffers) (tilev13 once found 100,000 unconnected).
proc nsup {} {
  set n 0
  foreach i [[ord::get_db_block] getInsts] { foreach it [$i getITerms] {
    set t [[$it getMTerm] getSigType]; if {($t eq "POWER" || $t eq "GROUND") && [$it getNet] eq "NULL"} { incr n } } }
  return $n
}
set ns0 [nsup]
add_global_connection -net {VDD} -inst_pattern {.*} -pin_pattern {^VDD$} -power
add_global_connection -net {VDD} -inst_pattern {.*} -pin_pattern {^VDDPE$}
add_global_connection -net {VDD} -inst_pattern {.*} -pin_pattern {^VDDCE$}
add_global_connection -net {VSS} -inst_pattern {.*} -pin_pattern {^VSS$} -ground
add_global_connection -net {VSS} -inst_pattern {.*} -pin_pattern {^VSSE$}
global_connect
puts "SUPPLY supply pins not connected to a power net: before $ns0, after [nsup]"
