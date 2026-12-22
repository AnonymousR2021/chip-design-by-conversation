# 1 GHz (asap7 library time unit is ps). Inputs / outputs leave 12.5% to the outside (same as the ORFS examples; all gemm_top5 inputs are registered at the boundary).
current_design gemm_top5
set clk_period 1000
create_clock -name clk -period $clk_period [get_ports clk]
create_clock -name vclk -period $clk_period
set_input_delay [expr $clk_period * 0.125] -clock vclk [all_inputs -no_clocks]
set_output_delay [expr $clk_period * 0.125] -clock vclk [all_outputs]
# round 4 / fallback round: hard-block I/O budget -- the clocks of neighboring modules also arrive late through the clock tree; virtual clock latency = flip-flop clock insertion delay measured in round 3
set_clock_latency 1300 [get_clocks vclk]

# rounds 21 / 22: I/O hold is not repaired by ORFS (I/O hold of a standalone hard block comes from the virtual-clock assumption; inside the tile it becomes an internal path)
set_false_path -hold -from [all_inputs -no_clocks]
set_false_path -hold -to [all_outputs]
