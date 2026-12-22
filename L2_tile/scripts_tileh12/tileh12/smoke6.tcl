source /gds/clktrunk_t.tcl
set_propagated_clock [get_clocks clk]
# h6: post-CTS path checks (estimated parasitics): internal (incl. into/out of the hard block) SS setup / FF hold; cross-tile pair = output + input (same corner)
proc wsc {dly c args} {
  set m none
  foreach p [find_timing_paths -path_delay $dly -corner $c -group_path_count 1 -endpoint_path_count 1 {*}$args] { set s [get_property $p slack]; if {$m eq "none" || $s < $m} { set m $s } }
  return $m
}
puts "CTSSTA int [wsc max wc -from [get_clocks clk] -to [get_clocks clk]] [wsc min bc -from [get_clocks clk] -to [get_clocks clk]]"
foreach {k o i} {dn dn_out dn_in up up_out up_in} {
  puts "CTSSTA ${k}_out [wsc max wc -to [get_ports "${o}\[*\]"]] [wsc min bc -to [get_ports "${o}\[*\]"]]"
  puts "CTSSTA ${k}_in [wsc max wc -from [get_ports "${i}\[*\]"]] [wsc min bc -from [get_ports "${i}\[*\]"]]"
}
puts "==END=="
