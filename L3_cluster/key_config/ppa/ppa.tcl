read_liberty /OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_AO_RVT_TT_nldm_211120.lib.gz
read_liberty /OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_DFFHQNH2V2X_RVT_TT_nldm_FAKE.lib
read_liberty /OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_DFFHQNV2X_RVT_TT_nldm_FAKE.lib
read_liberty /OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_DFFHQNV4X_RVT_TT_nldm_FAKE.lib
read_liberty /OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_INVBUF_RVT_TT_nldm_220122.lib.gz
read_liberty /OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_OA_RVT_TT_nldm_211120.lib.gz
read_liberty /OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_SEQ_RVT_TT_nldm_220123.lib
read_liberty /OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_SIMPLE_RVT_TT_nldm_211120.lib.gz
read_liberty /gds/ppa/npu_tile_tt.lib
read_db /gds/orfs/results/asap7/npu_clu/base/6_final.odb
read_sdc /gds/constraint_sta.sdc
read_spef /gds/orfs/results/asap7/npu_clu/base/6_final.spef
set_propagated_clock [get_clocks clk]
set ACTS {0.1 0.2}
proc ws {dly} { set m none
  foreach p [find_timing_paths -path_delay $dly -from [get_clocks clk] -to [get_clocks clk] -group_path_count 1 -endpoint_path_count 1] { set s [get_property $p slack]; if {$m eq "none" || $s < $m} { set m $s } }
  return [expr {$m eq "none" ? "none" : [format %.1f $m]}] }
proc nv {dly} { return [llength [find_timing_paths -path_delay $dly -from [get_clocks clk] -to [get_clocks clk] -slack_max 0 -group_path_count 200000 -endpoint_path_count 1]] }
puts "TT clu setup [ws max] (violations [nv max]) hold [ws min] (violations [nv min])"
foreach a $ACTS {
  set_power_activity -global -activity $a -duty 0.5
  report_power > /gds/ppa/pwr_clu_$a.txt
  puts "PWRDONE $a"
}
# area by class (um^2): cell outline area
set blk [ord::get_db_block]; set u [expr {double([[[ord::get_db] getTech] getDbUnitsPerMicron])}]
set ck {}; foreach n [$blk getNets] { if {[$n getSigType] eq "CLOCK" || [regexp {^(clk|clknet_|ctrunk)} [$n getName]]} { foreach it [$n getITerms] { if {[$it isOutputSignal]} { dict set ck [[$it getInst] getName] 1 } } } }
array set A {}; array set N {}
foreach i [$blk getInsts] {
  set m [$i getMaster]; set mn [$m getName]; set nm [$i getName]
  set a [expr {[$m getWidth] / $u * [$m getHeight] / $u}]
  if {$mn eq "npu_tile"} { set k tile } elseif {[regexp {FILLER|TAPCELL|DECAP} $mn]} { set k fill } elseif {[regexp {^hold} $nm]} { set k hold } \
  elseif {[dict exists $ck $nm] || [regexp {^(clkbuf|ctrunk|clkload)} $nm]} { set k clock } elseif {[regexp {DFF|SDF|DHL|DLL} $mn]} { set k reg } else { set k logic }
  if {![info exists A($k)]} { set A($k) 0; set N($k) 0 }
  set A($k) [expr {$A($k) + $a}]; incr N($k)
}
set d [$blk getDieArea]; puts "AREA die [format %.1f [expr {[$d dx] / $u * [$d dy] / $u}]]"
foreach k {tile reg logic hold clock fill} { if {[info exists A($k)]} { puts "AREA $k [format %.1f $A($k)] $N($k)" } }
puts "==END=="
