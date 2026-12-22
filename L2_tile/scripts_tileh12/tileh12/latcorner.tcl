# compare clock arrival of register groups within the same corner (read-only). SS = wc, FF = bc. 2 samples per group; print the hold path to D (capture clock arrival at CLK)
source $::env(PLATFORM_DIR)/setRC.tcl
set_wire_rc -clock -layer M8
estimate_parasitics -placement
set_propagated_clock [get_clocks clk]
set blk [ord::get_db_block]; array set C {}
foreach i [$blk getInsts] {
  if {![regexp {DFF} [[$i getMaster] getName]]} continue
  if {![regexp {^(u_dq|DREP\.u_dm|u_dl|uq|UREP\.u_um)} [$i getName] -> g]} continue
  if {[info exists C($g)] && $C($g) >= 2} continue
  if {[info exists C($g)]} { incr C($g) } else { set C($g) 1 }
  set pn [string map {[ ? ] ? \\ {}} "[$i getName]/D"]
  foreach c {wc bc} {
    puts "==LAT $c $g [$i getName]=="
    if {[catch {report_checks -path_delay min -corner $c -to [get_pins $pn] -format full_clock_expanded -digits 1} e]} { puts "LERR $e" }
  }
}
puts "==END=="
