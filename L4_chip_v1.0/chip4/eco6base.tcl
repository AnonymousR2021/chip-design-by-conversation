source /gds/eco6meas.tcl
puts "B0_START [clock seconds]"
if {[catch {est} e]} { puts "B0_ERR parasitic estimation: $e"; exit 1 }
if {[catch {meas /gds/eco6_base.txt} e]} { puts "B0_ERR measure: $e"; exit 1 }
if {[catch {puts "B0_SLEW [nslew /gds/eco6_slew_base.txt]"}]} { puts "B0_SLEW ?" }
puts "B0_DONE [clock seconds]"
