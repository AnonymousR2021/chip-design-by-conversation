read_liberty /OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_AO_RVT_FF_nldm_211120.lib.gz
read_liberty /OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_INVBUF_RVT_FF_nldm_220122.lib.gz
read_liberty /OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_OA_RVT_FF_nldm_211120.lib.gz
read_liberty /OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_SIMPLE_RVT_FF_nldm_211120.lib.gz
read_liberty /OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_SEQ_RVT_FF_nldm_220123.lib
read_liberty /gds/macro/gemm_top5_ff.lib
read_db /gds/orfs/results/asap7/npu_tile/base/6_final.odb
read_sdc /gds/constraint_sta.sdc
read_spef /gds/orfs/results/asap7/npu_tile/base/6_final.spef
set_propagated_clock [get_clocks clk]
set CN bc
set sta_crpr_enabled 1
proc ws {dly} {
  set m none
  foreach p [find_timing_paths -path_delay $dly -from [get_clocks clk] -to [get_clocks clk] -group_path_count 1 -endpoint_path_count 1] {
    set s [get_property $p slack]; if {$m eq "none" || $s < $m} { set m $s }
  }
  if {$m eq "none"} { return "none" }
  return [format %.1f $m]
}
proc nv {dly} { return [llength [find_timing_paths -path_delay $dly -from [get_clocks clk] -to [get_clocks clk] -slack_max 0 -group_path_count 200000 -endpoint_path_count 1]] }
foreach d {0 2 4 6 8 10} {
  set e [expr {1.0 - $d / 100.0}]; set l [expr {1.0 + $d / 100.0}]
  set_timing_derate -early $e
  set_timing_derate -late $l
  puts "OCV $CN d=$d% setup [ws max] (violations [nv max]) hold [ws min] (violations [nv min])"
}
puts "==END=="
