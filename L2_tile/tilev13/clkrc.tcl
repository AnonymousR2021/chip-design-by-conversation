# tile v8: clock wire RC uses calibrated values
source /gds/rccal.tcl
if {[catch {set_dont_use [get_lib_cells {*/BUFx2_ASAP7_75t_R */BUFx3_ASAP7_75t_R */HB1xp67_ASAP7_75t_R */HB2xp67_ASAP7_75t_R */HB3xp67_ASAP7_75t_R */HB4xp67_ASAP7_75t_R }]} e]} { puts "DUSEERR $e" } else { puts "DUSE BUFx2_ASAP7_75t_R BUFx3_ASAP7_75t_R HB1xp67_ASAP7_75t_R HB2xp67_ASAP7_75t_R HB3xp67_ASAP7_75t_R HB4xp67_ASAP7_75t_R" }
source /gds/clktrunk.tcl
source /gds/mdly.tcl
macro_clk_delay 0 BUFx2_ASAP7_75t_R
