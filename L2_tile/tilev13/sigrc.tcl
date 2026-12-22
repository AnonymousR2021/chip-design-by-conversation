# tile v8: signal wire RC uses calibrated values
source /gds/rccal.tcl
puts "SIGRC rccal"
if {[catch {set_dont_use [get_lib_cells {*/BUFx2_ASAP7_75t_R */BUFx3_ASAP7_75t_R */HB1xp67_ASAP7_75t_R */HB2xp67_ASAP7_75t_R */HB3xp67_ASAP7_75t_R */HB4xp67_ASAP7_75t_R }]} e]} { puts "DUSEERR $e" } else { puts "DUSE BUFx2_ASAP7_75t_R BUFx3_ASAP7_75t_R HB1xp67_ASAP7_75t_R HB2xp67_ASAP7_75t_R HB3xp67_ASAP7_75t_R HB4xp67_ASAP7_75t_R" }
