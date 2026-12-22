read_liberty /q/lib_FF/asap7sc7p5t_AO_RVT_FF_nldm_211120.lib
read_liberty /q/lib_FF/asap7sc7p5t_DFFHQNH2V2X_RVT_FF_nldm_FAKE.lib
read_liberty /q/lib_FF/asap7sc7p5t_DFFHQNV2X_RVT_FF_nldm_FAKE.lib
read_liberty /q/lib_FF/asap7sc7p5t_DFFHQNV4X_RVT_FF_nldm_FAKE.lib
read_liberty /q/lib_FF/asap7sc7p5t_INVBUF_RVT_FF_nldm_220122.lib
read_liberty /q/lib_FF/asap7sc7p5t_OA_RVT_FF_nldm_211120.lib
read_liberty /q/lib_FF/asap7sc7p5t_SEQ_RVT_FF_nldm_220123.lib
read_liberty /q/lib_FF/asap7sc7p5t_SIMPLE_RVT_FF_nldm_211120.lib
read_liberty /q/lib_FF/asap7sc7p5t_SIMPLE_RVT_FF_nldm_250407.lib
read_liberty /gds/sram/sram_128x512_m8.lib
read_liberty /gds/sram/sram_16x1024_m16.lib
read_liberty /gds/sram/sram_256x1024_m256.lib
read_liberty /gds/sram/sram_256x256_m256.lib
read_liberty /gds/sram/sram_384x1024_m384.lib
read_liberty /gds/sram/sram_4x1024_m4.lib
read_liberty /gds/sram/sram_5x1024_m5.lib
read_db /res/6_final.odb
read_sdc /res/6_final.sdc
read_spef /res/6_final.spef; puts "SPEF_OK"
set_propagated_clock [all_clocks]
proc ws {dly args} {
  set m none
  foreach p [find_timing_paths -path_delay $dly -group_path_count 1 -endpoint_path_count 1 {*}$args] {
    set s [get_property $p slack]; if {$m eq "none" || $s < $m} { set m $s }
  }
  return $m
}
foreach {k f t} {int clk clk in vclk clk out clk vclk} {
  if {[catch {puts "GRP $k [ws max -from [get_clocks $f] -to [get_clocks $t]] [ws min -from [get_clocks $f] -to [get_clocks $t]]"} e]} { puts "GRPERR $k $e" }
}
puts "==SKEW=="; report_clock_skew -digits 3
puts "==INTPATH=="
catch {report_checks -path_delay max -from [get_clocks clk] -to [get_clocks clk] -digits 1}
catch {report_checks -path_delay min -from [get_clocks clk] -to [get_clocks clk] -digits 1}
puts "==HOLDN=="
catch {puts "HOLDVIOL [llength [find_timing_paths -path_delay min -slack_max 0 -group_path_count 100000 -endpoint_path_count 1]]"}
