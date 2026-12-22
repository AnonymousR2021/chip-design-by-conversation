source $::env(PLATFORM_DIR)/setRC.tcl
set_wire_rc -clock -layer M8   ;# set clock-net RC only (clkrc.tcl must not be sourced: it would build the trunk again)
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
set nm 0
foreach it [[$blk findInst u] getITerms] {
  if {![$it isInputSignal] || [$it getNet] eq "NULL" || [[$it getMTerm] getName] eq "clk"} continue
  set pn [string map {[ ? ] ? \\ {}} "u/[[$it getMTerm] getName]"]
  puts "==SIDE M u/clk $pn=="; if {[catch {report_checks -path_delay min -to [get_pins $pn] -format full_clock_expanded -digits 1} e]} { puts "MERR $e" }
  if {[incr nm] >= 3} break
}
puts "==END=="
