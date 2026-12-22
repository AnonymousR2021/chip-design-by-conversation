# hierarchical tile: period 1429 ps. I/O referenced to vclk; vclk latency = clock latency of the chain registers (TLAT = 1400 ps; about this much after the clock tree is balanced to the hard-block insertion delay).
#   Adjacent tiles are the same design, so the budget is split between the two sides: external setup 714 ps, external hold 0 ps (>= 0 on each side means >= 0 between tiles).
current_design npu_tile
create_clock -name clk -period 1429 [get_ports clk]
create_clock -name vclk -period 1429
set_clock_latency 1400 [get_clocks vclk]
set_clock_latency 1400 [get_clocks clk]
set_input_delay  -max 714 -clock vclk [all_inputs -no_clocks]
set_input_delay  -min 0 -clock vclk [all_inputs -no_clocks]
set_output_delay -max 714 -clock vclk [all_outputs]
set_output_delay -min 0 -clock vclk [all_outputs]
# v10: the two sides of cross-tile paths split the budget by actual routing (each pair still sums to one period; pair margin = output side + input side, unchanged):
#   downstream: u_dm at the midpoint, output side (u_dm -> dn_out) long -> only 400 ps left externally; input side (dn_in -> u_dq) very short -> 1029 ps externally
#   upstream: uq at the midpoint, input side (up_in -> uq) long -> only 400 ps left externally; output side (u_um -> up_out) very short -> 1029 ps externally
set_output_delay -max 400 -clock vclk [get_ports {dn_out[*]}]
set_input_delay  -max 1029 -clock vclk [get_ports {dn_in[*]}]
set_input_delay  -max 400 -clock vclk [get_ports {up_in[*]}]
set_output_delay -max 1029 -clock vclk [get_ports {up_out[*]}]
set_false_path -from [get_ports {tile_id[*]}]
# v7b: I/O hold is not repaired by ORFS (cross-tile hold is checked as pairs in signoff STA)
set_false_path -hold -from [all_inputs -no_clocks]
set_false_path -hold -to [all_outputs]
