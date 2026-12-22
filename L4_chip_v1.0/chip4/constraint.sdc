# chip: period 1429 ps. Chip I/O is a false path during P&R (reported only, not counted, as in the 16-tile); signoff reports it separately.
current_design npu_chip
create_clock -name clk -period 1429 [get_ports clk]
set_false_path -from [all_inputs -no_clocks]
set_false_path -to [all_outputs]
