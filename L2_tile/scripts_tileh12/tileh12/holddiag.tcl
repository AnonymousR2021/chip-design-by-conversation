# where are the post-CTS hold violations (read-only): classified by endpoint (hard-block input u/... / output port / register), worst few per class
source $::env(PLATFORM_DIR)/setRC.tcl
set_wire_rc -clock -layer M8
estimate_parasitics -placement
set_propagated_clock [get_clocks clk]
catch { puts "WORSTHOLD [sta::format_time [sta::worst_slack_cmd min] 1]" }
set ps [find_timing_paths -path_delay min -slack_max 0 -group_path_count 20000 -endpoint_path_count 1]
array set N {}; array set W {}; array set E {}
foreach p $ps {
  set ep [get_full_name [get_property $p endpoint]]; set s [get_property $p slack]
  if {[regexp {^u/} $ep]} { set k hb_input } elseif {![regexp {/} $ep]} { set k output_port } else { regexp {^([A-Za-z_.]+)} $ep -> k; set k "register $k" }
  if {[info exists N($k)]} { incr N($k) } else { set N($k) 1; set W($k) $s; set E($k) $ep }
  if {$s < $W($k)} { set W($k) $s; set E($k) $ep }
}
puts "HOLDVIOL total [llength $ps]"
foreach k [lsort [array names N]] { puts "HOLDCLASS $k: $N($k) paths, worst [format %.1f $W($k)] ps ($E($k))" }
puts "==WORSTPATH=="
report_checks -path_delay min -format full_clock_expanded -digits 1
puts "==END=="
