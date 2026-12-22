# 2-tile: period 1429 ps. I/O referenced to vclk; vclk latency = clock latency of the cluster-head registers HLAT (1400 ps).
current_design npu_array
create_clock -name clk -period 1429 [get_ports clk]
create_clock -name vclk -period 1429
set_clock_latency 1400 [get_clocks vclk]
set_input_delay  -max 714 -clock vclk [all_inputs -no_clocks]
set_input_delay  -min 0 -clock vclk [all_inputs -no_clocks]
set_output_delay -max 714 -clock vclk [all_outputs]
set_output_delay -min 0 -clock vclk [all_outputs]
# pair6: I/O hold set as false path (same as tile signoff). The vclk latency is a fixed number (1400, not corner-dependent); once the FIFO clock is advanced, FF hold at the cl_mr_* output ports
#   computes to about -430, and the repair tool would insert a string of hold buffers at the output ports, breaking SS setup (the same over-repair as pair5's mr_*). Real I/O timing is decided at the full chip.
set_false_path -hold -from [all_inputs -no_clocks]
set_false_path -hold -to [all_outputs]
# I/O not repaired by ORFS (setup + hold; cluster I/O is decided at the full chip and reported separately at signoff)
set_false_path -from [all_inputs -no_clocks]
set_false_path -to [all_outputs]
