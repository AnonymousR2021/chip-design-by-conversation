# smoke9 (read-only, 1 ~ 2 minutes): on tilev7f's 4_cts.odb try the Tcl newly added in v8: rccal.tcl (set_layer_rc + set_wire_rc), unset_path_exceptions, transition count
source $::env(PLATFORM_DIR)/setRC.tcl
if {[catch {source /gds/rccal.tcl} e]} { puts "SMKERR rccal $e" }
estimate_parasitics -placement
puts "==N1=="; report_net -digits 2 clk_R
# whether set_layer_rc took effect: set wire RC with "-layer M8"; if clk_R is also about 78 fF (instead of the original about 42), the M8 layer RC has been replaced by the calibrated value
set_wire_rc -clock -layer M8; estimate_parasitics -placement
puts "==N2=="; report_net -digits 2 clk_R
source /gds/rccal.tcl; estimate_parasitics -placement
set_propagated_clock [get_clocks clk]
proc wsc {dly c args} {
  set m none
  foreach p [find_timing_paths -path_delay $dly -corner $c -group_path_count 1 -endpoint_path_count 1 {*}$args] { set s [get_property $p slack]; if {$m eq "none" || $s < $m} { set m $s } }
  return $m
}
puts "SMK before dn_in_hold [wsc min bc -from [get_ports {dn_in[*]}]]"
if {[catch {unset_path_exceptions -hold -from [all_inputs -no_clocks]; unset_path_exceptions -hold -to [all_outputs]} e]} { puts "SMKERR unset $e" } else { puts "SMK UNSET_OK" }
puts "SMK after dn_in_hold [wsc min bc -from [get_ports {dn_in[*]}]] dn_out_hold [wsc min bc -to [get_ports {dn_out[*]}]]"
puts "SMK int [wsc max wc -from [get_clocks clk] -to [get_clocks clk]] [wsc min bc -from [get_clocks clk] -to [get_clocks clk]]"
puts "SMK slew [sta::max_slew_violation_count] cap [sta::max_capacitance_violation_count]"
puts "==END=="
