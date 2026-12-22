read_liberty /OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_AO_RVT_SS_nldm_211120.lib.gz
read_liberty /OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_INVBUF_RVT_SS_nldm_220122.lib.gz
read_liberty /OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_OA_RVT_SS_nldm_211120.lib.gz
read_liberty /OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_SEQ_RVT_SS_nldm_220123.lib
read_liberty /OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_SIMPLE_RVT_SS_nldm_211120.lib.gz
read_lef /OpenROAD-flow-scripts/flow/platforms/asap7/lef/asap7_tech_1x_201209.lef
read_lef /out/npu_array.lef
read_liberty /out/npu_array_ss.lib
read_verilog /out/etm_top.v
link_design etm_top
create_clock -name clk -period 1429 [get_ports clk]
set_propagated_clock [all_clocks]
set_input_delay 0 -clock clk [all_inputs -no_clocks]
set_output_delay 0 -clock clk [all_outputs]
proc sl {dly args} { set m none
  foreach p [find_timing_paths -path_delay $dly -group_path_count 1 -endpoint_path_count 1 {*}$args] { set s [get_property $p slack]; if {$m eq "none" || $s < $m} { set m $s } }
  return [expr {$m eq "none" ? "none" : [format %.2f $m]}] }
set fp [open /out/ports.txt r]
while {[gets $fp ln] >= 0} {
  set d [lindex $ln 0]; set n [lindex $ln 1]
  if {[catch {set p [get_ports $n]} e] || [llength $p] == 0} { puts "EP $n noport"; continue }
  if {$d eq "input"} { set a [list -from $p] } else { set a [list -to $p] }
  puts "EP $n [sl max {*}$a] [sl min {*}$a]"
}
close $fp
puts "==END=="
