read_liberty /OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_AO_RVT_SS_nldm_211120.lib.gz
read_liberty /OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_INVBUF_RVT_SS_nldm_220122.lib.gz
read_liberty /OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_OA_RVT_SS_nldm_211120.lib.gz
read_liberty /OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_SEQ_RVT_SS_nldm_220123.lib
read_liberty /OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_SIMPLE_RVT_SS_nldm_211120.lib.gz
read_liberty /gds/macro/gemm_top5_ss.lib
read_db /gds/orfs/results/asap7/npu_tile/base/6_final.odb
read_sdc /gds/constraint_sta.sdc
if {[file exists /gds/orfs/results/asap7/npu_tile/base/6_final.spef]} { read_spef /gds/orfs/results/asap7/npu_tile/base/6_final.spef; puts PARA_SPEF } else { source $::env(PLATFORM_DIR)/setRC.tcl; estimate_parasitics -placement; puts PARA_EST }
set_propagated_clock [get_clocks clk]
proc ws {dly args} {
  set m none
  foreach p [find_timing_paths -path_delay $dly -group_path_count 1 -endpoint_path_count 1 {*}$args] { set s [get_property $p slack]; if {$m eq "none" || $s < $m} { set m $s } }
  return $m
}
puts "STA int [ws max -from [get_clocks clk] -to [get_clocks clk]] [ws min -from [get_clocks clk] -to [get_clocks clk]]"
foreach {k o i} {dn dn_out dn_in up up_out up_in} {
  puts "STA ${k}_out [ws max -to [get_ports "${o}\[*\]"]] [ws min -to [get_ports "${o}\[*\]"]]"
  puts "STA ${k}_in [ws max -from [get_ports "${i}\[*\]"]] [ws min -from [get_ports "${i}\[*\]"]]"
}
puts "STA mr_out [ws max -to [get_ports mr_*]] [ws min -to [get_ports mr_*]]"
if {[catch {puts "STASLEW [sta::max_slew_violation_count] [sta::max_capacitance_violation_count]"}]} { puts "STASLEW none none" }
puts "==LAT=="; catch {report_clock_skew -digits 1}
puts "==WORST=="; catch {report_checks -path_delay max -from [get_clocks clk] -to [get_clocks clk] -digits 1}; catch {report_checks -path_delay min -digits 1}
