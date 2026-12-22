# Item 0 (read-only): in tile signoff, do the setup / hold requirements of the hard-block abstract (.lib) on hard-block input ports include the hard block's internal clock latency?
#   Reference (full hard block, 700 MHz, hard-block clk-pin clock edge = 0): latest data arrival  aw_row 1929 / ms_rv 1917 / cfg_res 2757 ps;
#                                                      earliest data arrival (hold) aw_row 1282 / ms_rv 1319 / cfg_res 1419 ps.
#   Here: with u/clk arrival as the same reference, see what "latest / earliest arrival" the abstract gives = (data required time - u/clk arrival).
if {[file exists $::env(RESULTS_DIR)/6_final.spef]} { read_spef $::env(RESULTS_DIR)/6_final.spef; puts "PARA SPEF" }
set_propagated_clock [get_clocks clk]
foreach p {aw_row?0? ms_rv cfg_res} {
  foreach {d c} {max wc min wc} {
    puts "==ETM $p $d $c=="
    if {[catch {report_checks -path_delay $d -corner $c -to [get_pins "u/$p"] -format full_clock_expanded -digits 1} e]} { puts "EERR $e" }
  }
}
puts "==END=="
