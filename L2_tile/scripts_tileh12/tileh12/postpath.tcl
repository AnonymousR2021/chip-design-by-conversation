# full post-route (SPEF) clock path (read-only), compared with the same path after CTS: which stages add the extra 0.7 ns
if {[file exists $::env(RESULTS_DIR)/6_final.spef]} { read_spef $::env(RESULTS_DIR)/6_final.spef; puts "PARA SPEF" }
set_propagated_clock [get_clocks clk]
puts "==P1 u_dl/q4 hold (SS)=="
report_checks -path_delay min -corner wc -to [get_pins {u_dl/q?4?$_DFF_P_/D}] -format full_clock_expanded -fields {cap fanout} -digits 1
puts "==P2 worst inside the tile (SS setup)=="
report_checks -path_delay max -corner wc -from [get_clocks clk] -to [get_clocks clk] -format full_clock_expanded -fields {cap fanout} -digits 1
puts "==END=="
