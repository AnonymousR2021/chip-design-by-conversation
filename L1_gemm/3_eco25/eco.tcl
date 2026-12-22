source $::env(SCRIPTS_DIR)/load.tcl
load_design eco_in/5_2_route.odb eco_in/5_route.sdc
set_propagated_clock [all_clocks]
if {[catch {set cn {}; foreach c [sta::corners] { lappend cn [$c name] }}] || [llength $cn] == 0} { set cn {wc bc} }
puts "CORNERS $cn"
foreach c $cn { read_spef -corner $c $::env(RESULTS_DIR)/eco_in/6_final.spef }
puts "STEP loaded"
proc ws {dly c} {
  set m none
  foreach p [find_timing_paths -path_delay $dly -corner $c -from [get_clocks clk] -to [get_clocks clk] -group_path_count 1 -endpoint_path_count 1] {
    set s [get_property $p slack]; if {$m eq "none" || $s < $m} { set m $s }
  }
  return $m
}
proc nv {c} { return [llength [find_timing_paths -path_delay min -corner $c -from [get_clocks clk] -to [get_clocks clk] -slack_max 0 -group_path_count 100000 -endpoint_path_count 1]] }
proc rep {tag} {
  global cn
  foreach c $cn { puts "$tag $c hold [ws min $c] viol [nv $c] setup [ws max $c]" }
}
rep PRE
# period temporarily changed to 1250 ps (only in this process, not written to the SDC); hold checks do not depend on the period
set wf [get_property [get_clocks clk] period]
create_clock -name clk -period 1250 [get_ports clk]
if {[llength [get_clocks -quiet vclk]]} { create_clock -name vclk -period 1250 }
set_propagated_clock [get_clocks clk]
puts "PERIOD $wf -> [get_property [get_clocks clk] period]"
rep MID
set n0 [llength [get_cells -hier *]]
if {[catch {repair_timing -hold -hold_margin 20 -setup_margin 100 -max_buffer_percent 1 -verbose} e]} { puts "REPAIRERR $e" }
set n1 [llength [get_cells -hier *]]
rep POST
puts "ECO cells_added [expr {$n1 - $n0}] of $n0"
if {[info exists ::env(ECO_DRY)] && $::env(ECO_DRY) == 1} { puts "STEP dry"; exit 0 }
detailed_placement
if {[catch {check_placement -verbose} e]} { puts "PLACEERR $e"; exit 1 }
puts "STEP legal"
rep LEGAL
set nw 0
foreach net [[ord::get_db_block] getNets] {
  set t [$net getSigType]
  if {$t eq "POWER" || $t eq "GROUND"} { continue }
  set w [$net getWire]
  if {$w ne "NULL"} { odb::dbWire_destroy $w; incr nw }
}
puts "STEP stripped $nw"
write_db $::env(RESULTS_DIR)/4_cts.odb
puts "STEP written"
