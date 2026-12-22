read_liberty /OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_AO_RVT_SS_nldm_211120.lib.gz
read_liberty /OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_INVBUF_RVT_SS_nldm_220122.lib.gz
read_liberty /OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_OA_RVT_SS_nldm_211120.lib.gz
read_liberty /OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_SEQ_RVT_SS_nldm_220123.lib
read_liberty /OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_SIMPLE_RVT_SS_nldm_211120.lib.gz
read_liberty /gds/macro/gemm_top5_ss.lib
read_db /t/orfs/results/asap7/npu_tile/base/6_final.odb
create_clock -name clk -period 1429 [get_ports clk]
read_spef /t/orfs/results/asap7/npu_tile/base/6_final.spef
set_propagated_clock [all_clocks]
puts "LOAD_OK"
if {[catch {write_abstract_lef -bloat_occupied_layers /out/npu_tile.lef} e]} {
  puts "LEF_BLOAT_FAIL: $e"
  if {[catch {write_abstract_lef /out/npu_tile.lef} e2]} { puts "LEF_FAIL: $e2" } else { puts "LEF_OK (plain)" }
} else { puts "LEF_OK (bloat_occupied_layers)" }
set blk [ord::get_db_block]
foreach t [$blk getBTerms] {
  set st [$t getSigType]
  if {$st ne "POWER" && $st ne "GROUND"} continue
  set L {}
  foreach bp [$t getBPins] { foreach b [$bp getBoxes] { lappend L [[$b getTechLayer] getName] } }
  set cnt {}; foreach l [lsort -unique $L] { lappend cnt "$l x[llength [lsearch -all $L $l]]" }
  puts "PWRPIN [$t getName] $st [join $cnt {, }]"
}
set d [$blk getDieArea]; puts "DIE [expr {[$d dx] / 1000.0}] x [expr {[$d dy] / 1000.0}] um"
puts "NBTERM [llength [$blk getBTerms]]"
if {[catch {write_timing_model -library_name npu_tile_ss -cell_name npu_tile /out/npu_tile_ss.lib} e]} { puts "LIB_FAIL: $e" } else { puts "LIB_OK" }
puts "==END=="
