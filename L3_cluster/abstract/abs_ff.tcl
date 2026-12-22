read_liberty /OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_AO_RVT_FF_nldm_211120.lib.gz
read_liberty /OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_INVBUF_RVT_FF_nldm_220122.lib.gz
read_liberty /OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_OA_RVT_FF_nldm_211120.lib.gz
read_liberty /OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_SIMPLE_RVT_FF_nldm_211120.lib.gz
read_liberty /OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_SEQ_RVT_FF_nldm_220123.lib
read_liberty /gds/macro/npu_tile_ff.lib
read_db /gds/orfs/results/asap7/npu_clu/base/6_final.odb
create_clock -name clk -period 1429 [get_ports clk]
read_spef /gds/orfs/results/asap7/npu_clu/base/6_final.spef
set_propagated_clock [all_clocks]
puts "LOAD_OK"
if {[catch {write_timing_model -library_name npu_array_ff -cell_name npu_array /out/npu_array_ff.lib} e]} { puts "LIB_FAIL: $e" } else { puts "LIB_OK" }
puts "==END=="
