source /gds/eco4meas.tcl
puts "B0_START [clock seconds]"
if {[catch {est} e]} { puts "B0_ERR parasitic estimation: $e"; exit 1 }
if {[catch {meas /gds/eco4_base.txt} e]} { puts "B0_ERR measure: $e"; exit 1 }
puts "B0_DONE [clock seconds]"
