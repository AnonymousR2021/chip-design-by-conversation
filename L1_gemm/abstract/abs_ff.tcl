read_liberty /gds/mcsta/lib_FF/asap7sc7p5t_AO_RVT_FF_nldm_211120.lib
read_liberty /gds/mcsta/lib_FF/asap7sc7p5t_DFFHQNH2V2X_RVT_FF_nldm_FAKE.lib
read_liberty /gds/mcsta/lib_FF/asap7sc7p5t_DFFHQNV2X_RVT_FF_nldm_FAKE.lib
read_liberty /gds/mcsta/lib_FF/asap7sc7p5t_DFFHQNV4X_RVT_FF_nldm_FAKE.lib
read_liberty /gds/mcsta/lib_FF/asap7sc7p5t_INVBUF_RVT_FF_nldm_220122.lib
read_liberty /gds/mcsta/lib_FF/asap7sc7p5t_OA_RVT_FF_nldm_211120.lib
read_liberty /gds/mcsta/lib_FF/asap7sc7p5t_SEQ_RVT_FF_nldm_220123.lib
read_liberty /gds/mcsta/lib_FF/asap7sc7p5t_SIMPLE_RVT_FF_nldm_211120.lib
read_liberty /gds/mcsta/lib_FF/asap7sc7p5t_SIMPLE_RVT_FF_nldm_250407.lib
read_liberty /gds/sram/sram_128x512_m8.lib
read_liberty /gds/sram/sram_16x1024_m16.lib
read_liberty /gds/sram/sram_256x1024_m256.lib
read_liberty /gds/sram/sram_256x256_m256.lib
read_liberty /gds/sram/sram_384x1024_m384.lib
read_liberty /gds/sram/sram_4x1024_m4.lib
read_liberty /gds/sram/sram_5x1024_m5.lib
read_db /res/6_final.odb
# define the clock only (6_final.sdc has the "I/O hold not repaired" false_path, which would leave no hold arcs in the .lib)
create_clock -name clk -period 1000 [get_ports clk]
read_spef /res/6_final.spef
set_propagated_clock [all_clocks]
puts "LOAD_OK"
if {[catch {write_timing_model -library_name gemm_top5_ff -cell_name gemm_top5 /out/gemm_top5_ff.lib} e]} { puts "LIB_FAIL: $e" } else { puts "LIB_OK" }
