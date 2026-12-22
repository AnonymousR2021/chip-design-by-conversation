source $::env(PLATFORM_DIR)/setRC.tcl
if {[file exists /gds/rccal.tcl] && 1} { source /gds/rccal.tcl } else {
  set_wire_rc -clock -layer M8   ;# set clock-net RC only (clkrc.tcl must not be sourced: it would build the trunk again)
  if {[file exists /gds/sigrc.tcl]} { source /gds/sigrc.tcl } }
estimate_parasitics -placement
set_propagated_clock [get_clocks clk]
puts "==LAT=="; catch {report_clock_latency -digits 1}
puts "==LATI=="; catch {report_clock_latency -include_internal_latency -digits 1}
set nb 0; foreach i [[ord::get_db_block] getInsts] { if {[regexp {^(clkbuf|clkload|delaybuf)} [$i getName]]} { incr nb } }
puts "CLKBUF $nb"
# sampling: 3 registers each from the left / right / top / bottom channels, print the path to their clock pins (capture clock of the hold check), plus one to a hard-block input (to see u/clk)
set blk [ord::get_db_block]; set m [[$blk findInst u] getBBox]; array set C {L 0 R 0 T 0 B 0}
foreach i [$blk getInsts] {
  if {![regexp {DFF} [[$i getMaster] getName]]} continue
  set b [$i getBBox]; set x [expr ([$b xMin]+[$b xMax])/2]; set y [expr ([$b yMin]+[$b yMax])/2]
  if {$x < [$m xMin]} { set s L } elseif {$x > [$m xMax]} { set s R } elseif {$y > [$m yMax]} { set s T } else { set s B }
  if {$C($s) >= 3} continue; incr C($s)
  set pn [string map {[ ? ] ? \\ {}} "[$i getName]/D"]
  puts "==SIDE $s [$i getName]=="; catch {report_checks -path_delay min -to [get_pins $pn] -format full_clock_expanded -digits 1}
}
# v9: clock arrival at the hard-block clk pin = launch clock of paths starting from u (the old method took the hold check to a hard-block input, which counted one extra period)
puts "==SIDE M u=="; catch {report_checks -path_delay min -from [get_cells u] -format full_clock_expanded -digits 1}
# h6: post-CTS path checks (estimated parasitics): internal (incl. into/out of the hard block) SS setup / FF hold; cross-tile pair = output + input (same corner)
proc wsc {dly c args} {
  set m none
  foreach p [find_timing_paths -path_delay $dly -corner $c -group_path_count 1 -endpoint_path_count 1 {*}$args] { set s [get_property $p slack]; if {$m eq "none" || $s < $m} { set m $s } }
  return $m
}
# v8: pair hold is computed too (ORFS does not repair it, but we look first): computed after removing the I/O-hold false_path
if {[catch {unset_path_exceptions -hold -from [all_inputs -no_clocks]; unset_path_exceptions -hold -to [all_outputs]} e]} { puts "UNSETERR $e" } else { puts "UNSET_OK" }
puts "CTSSTA int [wsc max wc -from [get_clocks clk] -to [get_clocks clk]] [wsc min bc -from [get_clocks clk] -to [get_clocks clk]]"
puts "CTSIO [wsc max wc -to [get_cells u]] [wsc min bc -to [get_cells u]] [wsc max wc -from [get_cells u]] [wsc min bc -from [get_cells u]]"
if {[catch {puts "CTSSLEW [sta::max_slew_violation_count] [sta::max_capacitance_violation_count]"} e]} { puts "CTSSLEW none none" }
puts "==SLEWTOP=="; catch {report_check_types -max_slew -max_capacitance -violators -digits 1}
foreach {k o i} {dn dn_out dn_in up up_out up_in} {
  puts "CTSSTA ${k}_out [wsc max wc -to [get_ports "${o}\[*\]"]] [wsc min bc -to [get_ports "${o}\[*\]"]]"
  puts "CTSSTA ${k}_in [wsc max wc -from [get_ports "${i}\[*\]"]] [wsc min bc -from [get_ports "${i}\[*\]"]]"
}
puts "==CTSWORST=="
catch {report_checks -path_delay max -corner wc -from [get_clocks clk] -to [get_clocks clk] -digits 1}
catch {report_checks -path_delay min -corner bc -from [get_clocks clk] -to [get_clocks clk] -digits 1}
foreach {k o i} {dn dn_out dn_in up up_out up_in} {
  catch {report_checks -path_delay max -corner wc -from [get_ports "${i}\[*\]"] -digits 1}
  catch {report_checks -path_delay min -corner bc -from [get_ports "${i}\[*\]"] -digits 1}
}
puts "==END=="
