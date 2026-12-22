utl::set_metrics_stage "globalroute__{}"
source $::env(SCRIPTS_DIR)/load.tcl
erase_non_stage_variables grt
load_design eco_in/5_1_grt_src.odb eco_in/5_1_grt_src.sdc
source_step_tcl PRE GLOBAL_ROUTE
puts "HAVE_ROUTES [grt::have_routes]"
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
puts "PERIOD [get_property [get_clocks clk] period]"
write_guides $::env(RESULTS_DIR)/eco_in/before.guide
puts "STEP guides_before"

set res_aware ""
append_env_var res_aware ENABLE_RESISTANCE_AWARE -resistance_aware 0
set allow_congestion ""
if { [lsearch -exact $::env(GLOBAL_ROUTE_ARGS) -allow_congestion] >= 0 } { set allow_congestion -allow_congestion }
if { [env_var_exists_and_non_empty DONT_USE_CELLS] } { set_dont_use $::env(DONT_USE_CELLS) }
set_placement_padding -global -left $::env(CELL_PAD_IN_SITES_DETAIL_PLACEMENT) -right $::env(CELL_PAD_IN_SITES_DETAIL_PLACEMENT)

if {[catch {global_route -start_incremental {*}$allow_congestion} e]} { puts "INCRERR start $e"; exit 1 }
puts "STEP incr_started"
set n0 [llength [get_cells -hier *]]
if {[catch {repair_timing -hold -hold_margin 20 -setup_margin 50 -max_buffer_percent 3 -verbose} e]} { puts "REPAIRERR $e" }
set n1 [llength [get_cells -hier *]]
rep POST
puts "ECO cells_added [expr {$n1 - $n0}] of $n0"
detailed_placement_helper -quiet
if {[catch {check_placement -placeable -verbose} e]} { puts "PLACEERR $e"; exit 1 }
puts "STEP legal"
if {[catch {global_route -end_incremental {*}$res_aware {*}$allow_congestion -congestion_report_file $::env(REPORTS_DIR)/congestion_eco12.rpt} e]} { puts "INCRERR end $e"; exit 1 }
puts "STEP incr_ended"
rep LEGAL
write_guides $::env(RESULTS_DIR)/eco_in/after.guide
puts "STEP guides_after"
if {[info exists ::env(ECO_DRY)] && $::env(ECO_DRY) == 1} { puts "STEP dry"; exit 0 }
orfs_write_db $::env(RESULTS_DIR)/5_1_grt.odb
orfs_write_sdc $::env(RESULTS_DIR)/5_1_grt.sdc
puts "STEP written"
